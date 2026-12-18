"""Watch training live: the network's trajectories redraw as it learns (hit and try).

Terminal 1 (training, any of these, with a snapshot every N steps):
    python scripts/05_refine.py --run baseline --live-every 1
    python scripts/11_evolve.py --run baseline --method cma-es --live-every 2
    python scripts/03_train.py  --run baseline --live-every 1          # BC, one snapshot per epoch
Terminal 2 (viewer, runs its flights on the CPU so it does not slow the GPU):
    python scripts/13_live_view.py --run baseline                      # 3D view
    python scripts/13_live_view.py --run baseline --view xy            # top-down
    python scripts/13_live_view.py --run baseline --save               # headless: writes live/live.png
    python scripts/13_live_view.py --run baseline --replay             # after training: replay the logged curve

The window is live: it redraws by itself whenever the trainer writes a new snapshot, and the
3D panel can be rotated/zoomed with the mouse at any time (the view angle is kept across redraws).
Keys / buttons in the window:
    m  (or button) -> FAST TIME-LAPSE: one frame per training snapshot, played at --timelapse-fps
                      (default 5 = 0.2 s per snapshot), covering up to --timelapse-max snapshots
    r  (or button) -> real-time clip of the last --clip-sec seconds
    e  (or "export PNG" button) -> save the current frame as a high-res PNG
Files go to runs/<run>/live/exports/ (.mp4, or .gif without imageio-ffmpeg).
Whole training as a time-lapse, even steps from before the viewer was opened: train with
    --live-every N --live-keep     (keeps every snapshot in live/snaps/, ~140 KB each)
then  python scripts/13_live_view.py --run <run> --render-history [--history-stride 5] Headless: --clip-on-exit writes a clip when you press Ctrl-C.

Panels: trajectories of a few fixed held-out start states (current net solid, last snapshots
fading out, expert dotted), the training curve, and a top-down endgame zoom near the target.
"""
import argparse, collections, json, os, time
from datetime import datetime
import numpy as np
import torch
import matplotlib
from _common import run_dir
from gcnet import dynamics as D
from gcnet.config import FlightConfig
from gcnet.model import GCNet
from gcnet.closed_loop import fly

TARGET = np.array([1.3, 0.0, 0.0])
COLORS = ["#2a6fdb", "#e07b00", "#2e9d4a", "#b03aa8", "#c0392b", "#16a085", "#7f8c8d", "#d35400"]
KKM = D.AU / 1e6   # AU -> thousand km


def read_metrics(path, stage):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                         # line being written right now
            if r.get("event") == "start":
                rows = [] if r.get("stage") == stage or stage is None else rows
                continue
            if stage is None or r.get("stage") == stage:
                rows.append(r)
    return rows


def fix_exports(folder):
    """Rename files without an extension by their magic bytes (mp4: 'ftyp' at byte 4; GIF8; PNG)."""
    if not os.path.isdir(folder):
        print("no folder", folder); return
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name)
        if not os.path.isfile(p) or os.path.splitext(name)[1]:
            continue
        with open(p, "rb") as fh:
            head = fh.read(12)
        ext = (".mp4" if head[4:8] == b"ftyp" else ".gif" if head[:4] == b"GIF8"
               else ".png" if head[:8] == b"\x89PNG\r\n\x1a\n" else None)
        if ext is None:
            print(f"? {name}: unknown content ({head[:8]!r}), left as is"); continue
        os.replace(p, p + ext)
        print(f"{name} -> {name + ext}")


def wait_for_eval(run, eval_from):
    """Start states come from the eval set. If this run has none yet (data still generating),
    borrow it from another run: every --seed 0 run has the same held-out starts. Else poll."""
    own = os.path.join(run, "data_eval.npz")
    alt = os.path.join(os.path.dirname(run), eval_from, "data_eval.npz") if eval_from else None
    cands = [own] + ([alt] if alt and os.path.abspath(alt) != os.path.abspath(own) else [])
    t0 = time.time()
    while True:
        for path in cands:
            if os.path.exists(path):
                try:
                    ev = np.load(path)
                    _ = ev["x_start"], ev["T64"], ev["states"]
                    if path != own:
                        print(f"[viewer] {own} not there yet; using start states from {path}")
                    return ev
                except Exception:
                    pass                          # still being written
        if int(time.time() - t0) % 30 == 0:
            print(f"[viewer] waiting for {own} (data generation still running?) ... Ctrl-C to stop")
        time.sleep(1)


def load_snapshot(path):
    for _ in range(10):
        try:
            return torch.load(path, map_location="cpu")
        except Exception:
            time.sleep(0.1)                     # file being replaced; try again
    return None


def main():
    f = FlightConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--n-flights", type=int, default=4)
    ap.add_argument("--mode", default="zoh", choices=["zoh", "continuous"])
    ap.add_argument("--dt", type=float, default=0.05, help="viewer flight step (0.05 is fast and close enough to look at)")
    ap.add_argument("--view", default="3d", choices=["3d", "xy"])
    ap.add_argument("--trail", type=int, default=4, help="how many earlier snapshots to show fading out")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between checks for a new snapshot")
    ap.add_argument("--zoom-km", type=float, default=3e6, help="endgame panel half-width")
    ap.add_argument("--save", action="store_true", help="no window; write runs/<run>/live/live.png on each update")
    ap.add_argument("--clip-sec", type=float, default=30.0, help="length of the rolling clip buffer")
    ap.add_argument("--clip-fps", type=float, default=4.0, help="frames per second kept for clips")
    ap.add_argument("--clip-scale", type=int, default=2,
                    help="real-time clip frames are 1400x700 divided by this (memory); time-lapse is always 1400x700")
    ap.add_argument("--timelapse-fps", type=float, default=5.0,
                    help="time-lapse speed: snapshots per second of video (5 = 0.2 s per snapshot)")
    ap.add_argument("--timelapse-max", type=int, default=1500, help="snapshot frames kept for the time-lapse")
    ap.add_argument("--render-history", action="store_true",
                    help="no window: render every snapshot kept by training's --live-keep into one time-lapse, then exit")
    ap.add_argument("--history-stride", type=int, default=1, help="with --render-history: use every Nth kept snapshot")
    ap.add_argument("--clip-on-exit", action="store_true", help="save a clip when you stop the viewer")
    ap.add_argument("--eval-from", default="baseline",
                    help="run to borrow data_eval.npz from while this run has none yet ('' = just wait)")
    ap.add_argument("--fix-exports", action="store_true",
                    help="give extension-less files in live/exports/ the right .mp4/.gif/.png by content, then exit")
    ap.add_argument("--replay", action="store_true", help="draw the latest snapshot and logged curve once, then wait")
    a = ap.parse_args()
    if a.save or a.render_history:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = run_dir(a.run)
    live = os.path.join(run, "live")
    if a.fix_exports:
        fix_exports(os.path.join(live, "exports")); return
    snap_path = os.path.join(live, "latest.pt")
    ev = wait_for_eval(run, a.eval_from)
    picks = np.linspace(0, len(ev["T64"]) - 1, a.n_flights).astype(int)
    x0 = torch.as_tensor(ev["x_start"][picks], dtype=torch.float32)
    T = torch.as_tensor(ev["T64"][picks], dtype=torch.float32)
    est = ev["states"][picks].astype(np.float64)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 4))   # leave the CPU to the trainer

    fig = plt.figure(figsize=(14, 7))
    ax = fig.add_subplot(1, 2, 1, projection="3d" if a.view == "3d" else None)
    axc = fig.add_subplot(2, 2, 2)
    axz = fig.add_subplot(2, 2, 4)
    # fixed layout (no per-frame tight_layout, which moved the panels as tick labels changed)
    fig.subplots_adjust(left=0.02, right=0.93, bottom=0.11, top=0.93, wspace=0.18, hspace=0.38)
    # fixed axis limits for the whole session, from the expert paths (+ Sun and target)
    pts = np.concatenate([est[..., :3].reshape(-1, 3), [[0, 0, 0], TARGET]])
    lo, hi = pts.min(0), pts.max(0); pad = 0.06 * (hi - lo)
    LIMS = [(lo[d] - pad[d], hi[d] + pad[d]) for d in range(3)]
    exports = os.path.join(live, "exports")
    frames = collections.deque(maxlen=max(2, int(a.clip_sec * a.clip_fps)))
    state = {"twin": None, "last_cap": 0.0}

    def stamp():
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def save_png(_=None):
        os.makedirs(exports, exist_ok=True)
        path = os.path.join(exports, f"frame_{stamp()}.png")
        fig.savefig(path, dpi=200, format="png")
        print("[viewer] exported", os.path.abspath(path))

    def write_video(imgs, fps, prefix):
        os.makedirs(exports, exist_ok=True)
        h = min(i.shape[0] for i in imgs); w = min(i.shape[1] for i in imgs)
        imgs = [i[:h - h % 2, :w - w % 2] for i in imgs]          # mp4 needs even sizes
        base = os.path.join(exports, f"{prefix}_{stamp()}")
        mp4, gif = base + ".mp4", base + ".gif"
        try:
            import imageio.v2 as iio                              # pip install imageio imageio-ffmpeg
            iio.mimsave(mp4, imgs, format="FFMPEG", fps=fps, macro_block_size=1)
            path = mp4
        except Exception as err:
            if os.path.exists(mp4):
                os.remove(mp4)                                    # half-written mp4
            from PIL import Image                                 # ships with matplotlib
            ims = [Image.fromarray(i) for i in imgs]
            ims[0].save(gif, format="GIF", save_all=True, append_images=ims[1:], loop=0,
                        duration=max(20, int(1000 / fps)))
            path = gif
            print(f"[viewer] mp4 unavailable ({type(err).__name__}: {err}); saved GIF instead. "
                  f"For mp4: pip install -r requirements.txt  (adds imageio + imageio-ffmpeg)")
        print(f"[viewer] saved {prefix} ({len(imgs)} frames, {len(imgs)/fps:.1f} s at {fps:g} fps) -> "
              f"{os.path.abspath(path)}")

    def save_clip(_=None):
        """Real-time clip of the last --clip-sec seconds (key r)."""
        if len(frames) < 2:
            print("[viewer] real-time buffer is still empty"); return
        write_video(list(frames), a.clip_fps, "clip")

    tl_frames = collections.deque(maxlen=a.timelapse_max)          # one JPEG per snapshot

    def to_frame(rgb, scale=None):
        """Fit any canvas image into one fixed frame size (letterboxed), so clips never jitter
        even if the window was resized or maximised in between."""
        from PIL import Image, ImageOps
        sc = a.clip_scale if scale is None else scale
        size = (int(1400 / sc) // 2 * 2, int(700 / sc) // 2 * 2)
        im = Image.fromarray(np.ascontiguousarray(rgb))
        return np.asarray(ImageOps.pad(im, size, color=(255, 255, 255)))

    def add_timelapse_frame():
        from PIL import Image
        import io
        for bax in button_axes:
            bax.set_visible(False)                # keep the buttons out of the video
        fig.canvas.draw()
        img = to_frame(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], scale=1)   # full 1400x700
        for bax in button_axes:
            bax.set_visible(True)
        b = io.BytesIO(); Image.fromarray(img).save(b, format="JPEG", quality=90)
        tl_frames.append(b.getvalue())

    def save_timelapse(_=None):
        """Fast time-lapse: one frame per training snapshot (key m)."""
        if len(tl_frames) < 2:
            print("[viewer] time-lapse needs at least 2 snapshots"); return
        from PIL import Image
        import io
        imgs = [np.asarray(Image.open(io.BytesIO(b)).convert("RGB")) for b in tl_frames]
        write_video(imgs, a.timelapse_fps, "timelapse")

    def pump(seconds):
        """Keep the GUI responsive (move, minimise, rotate, keys) without plt.pause, which
        calls show() and pops a minimised window back up on Windows."""
        if a.save:
            time.sleep(seconds); return
        fig.canvas.flush_events()
        fig.canvas.start_event_loop(seconds)

    def capture():
        now = time.time()
        if now - state["last_cap"] < 1.0 / a.clip_fps:
            return
        state["last_cap"] = now
        try:
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]   # last rendered frame, no redraw
        except Exception:
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        frames.append(to_frame(buf))

    button_axes = []
    if not a.save and not a.render_history:
        from matplotlib.widgets import Button
        btl = Button(fig.add_axes([0.62, 0.005, 0.11, 0.035]), "save time-lapse (m)")
        bclip = Button(fig.add_axes([0.74, 0.005, 0.12, 0.035]), f"last {a.clip_sec:.0f}s real-time (r)")
        bpng = Button(fig.add_axes([0.87, 0.005, 0.11, 0.035]), "export PNG (e)")
        button_axes += [btl.ax, bclip.ax, bpng.ax]
        btl.on_clicked(save_timelapse); bclip.on_clicked(save_clip); bpng.on_clicked(save_png)
        keys = {"m": save_timelapse, "r": save_clip, "e": save_png}
        fig.canvas.mpl_connect("key_press_event", lambda ev: keys[ev.key]() if ev.key in keys else None)
        plt.show(block=False)

    # placeholder until the first snapshot arrives, so the window is never just blank
    wait_txt = fig.text(0.5, 0.5, "", ha="center", va="center", fontsize=12,
                        bbox=dict(boxstyle="round", fc="#fff8e0", ec="#d0a000"))

    def show_waiting(msg):
        wait_txt.set_text(msg); wait_txt.set_visible(True)
        if a.save:
            fig.savefig(os.path.join(live, "live.png"), dpi=110) if os.path.isdir(live) else None
        else:
            fig.canvas.draw_idle()

    trail = []
    def draw_snapshot(snap):
        nonlocal trail
        wait_txt.set_visible(False)
        sd = snap["state_dict"]
        lw = sd.get("net.6.weight")
        if lw is not None and lw.shape[0] == 4 and "g" in sd:
            from gcnet.margin import MarginNet          # 6->3x128 body + 4th throttle output
            model = MarginNet(g=float(sd["g"]))
        else:
            model = GCNet()
        model.load_state_dict(sd); model.eval()
        res = fly(model, x0, T, dt=a.dt, mode=a.mode, control_dt=f.control_dt,
                  record_every=max(1, int(round(0.05 / a.dt))))
        tr = res["trajectory"].numpy().astype(np.float64)
        miss = res["pos_err_km"].numpy()
        trail = (trail + [tr])[-(a.trail + 1):]

        # --- trajectories ---
        elev, azim = (ax.elev, ax.azim) if a.view == "3d" else (None, None)
        ax.cla()
        for k in range(len(picks)):
            c = COLORS[k % len(COLORS)]
            for age, old in enumerate(trail[:-1][::-1], start=1):      # older = fainter
                al = 0.35 * (1 - age / (a.trail + 1))
                xs = (old[k, :, 0], old[k, :, 1]) + ((old[k, :, 2],) if a.view == "3d" else ())
                ax.plot(*xs, color=c, lw=0.8, alpha=al)
            xs = (tr[k, :, 0], tr[k, :, 1]) + ((tr[k, :, 2],) if a.view == "3d" else ())
            ax.plot(*xs, color=c, lw=1.6, label=f"flight {picks[k]}: {miss[k]/1e3:,.0f}k km")
            es = (est[k, :, 0], est[k, :, 1]) + ((est[k, :, 2],) if a.view == "3d" else ())
            ax.plot(*es, "k:", lw=0.8, alpha=0.6)
        tg = tuple(TARGET) if a.view == "3d" else tuple(TARGET[:2])
        ax.scatter(*tg, color="red", marker="*", s=160, zorder=5)
        ax.scatter(*((0, 0, 0) if a.view == "3d" else (0, 0)), color="gold", s=70, edgecolor="k")
        ax.set_xlim(*LIMS[0]); ax.set_ylim(*LIMS[1])
        if a.view == "3d":
            ax.set_zlim(*LIMS[2])
            span = [h - l for l, h in LIMS]
            ax.set_box_aspect((span[0], span[1], span[2] * 4)); ax.set_zlabel("z (AU, x4)")
        else:
            ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("x (AU)"); ax.set_ylabel("y (AU)")
        ax.set_title(f"{snap['stage']:<10s} step {snap['step']:>6d}   solid = now, faint = earlier, dotted = expert",
                     family="monospace", fontsize=10)
        ax.legend(fontsize=7, loc="upper left")
        if a.view == "3d" and len(trail) > 1:
            ax.view_init(elev=elev, azim=azim)      # keep the user's rotation

        # --- training curve ---
        rows = read_metrics(os.path.join(live, "metrics.jsonl"), snap["stage"])
        axc.cla()
        if state["twin"] is not None:
            state["twin"].remove(); state["twin"] = None   # old twin axis
        if rows:
            steps = np.array([r["step"] for r in rows])
            keys = sorted({k for r in rows for k in r["metrics"]})
            km_keys = [k for k in keys if "km" in k]
            loss_keys = [k for k in keys if k not in km_keys and "vel" not in k]
            axl = axc.twinx() if km_keys and loss_keys else axc
            if axl is not axc:
                state["twin"] = axl
            for key in km_keys:
                sx, sy = np.array([(r["step"], r["metrics"][key]) for r in rows if key in r["metrics"]]).T
                axc.semilogy(sx, sy, ".-", lw=1.6, ms=4, label=key)
            for key in loss_keys:
                sx, sy = np.array([(r["step"], r["metrics"][key]) for r in rows if key in r["metrics"]]).T
                axl.semilogy(sx, sy, "-", lw=0.8, alpha=0.6, color="gray" if axl is not axc else None, label=key)
            axc.set_xlim(0, max(1, steps.max()))
            if km_keys:
                axc.set_ylabel("validation miss (km)")
            if axl is not axc:
                axl.set_ylabel("training loss (gray)")
            axc.legend(fontsize=7, loc="upper right")
        axc.set_xlabel("step"); axc.set_title("training curve (log)"); axc.grid(alpha=0.3, which="both")

        # --- endgame zoom, top-down, relative to target ---
        axz.cla()
        for k in range(len(picks)):
            c = COLORS[k % len(COLORS)]
            for age, old in enumerate(trail[:-1][::-1], start=1):      # hit-and-try trail
                qo = (old[k, :, :2] - TARGET[:2]) * KKM
                mo = np.linalg.norm(qo, axis=1) * 1e3 < a.zoom_km * 1.5
                axz.plot(qo[mo, 0], qo[mo, 1], color=c, lw=0.8, alpha=0.4 * (1 - age / (a.trail + 1)))
                axz.plot(qo[-1, 0], qo[-1, 1], ".", color=c, alpha=0.4 * (1 - age / (a.trail + 1)))
            q = (tr[k, :, :2] - TARGET[:2]) * KKM
            dist = np.linalg.norm(q, axis=1) * 1e3
            m = dist < a.zoom_km * 1.5
            axz.plot(q[m, 0], q[m, 1], color=c, lw=1.4)
            axz.plot(q[-1, 0], q[-1, 1], "x", color=c, ms=8)
            qe = (est[k, :, :2] - TARGET[:2]) * KKM
            axz.plot(qe[:, 0], qe[:, 1], "k:", lw=0.8, alpha=0.6)
        axz.plot(0, 0, "r*", ms=14)
        L = a.zoom_km / 1e3
        axz.set_xlim(-L, L); axz.set_ylim(-L, L); axz.set_aspect("equal")
        axz.set_xlabel("Δx (10³ km)"); axz.set_ylabel("Δy (10³ km)")
        axz.set_title(f"endgame (top-down)  median miss of these {len(picks)}: {np.median(miss)/1e3:,.0f}k km")
        axz.grid(alpha=0.3)

        pass                                      # layout is fixed once at start
        return miss

    if a.render_history:
        snaps_dir = os.path.join(live, "snaps")
        files = sorted(os.listdir(snaps_dir)) if os.path.isdir(snaps_dir) else []
        files = [x for x in files if x.endswith(".pt")][::max(1, a.history_stride)]
        if len(files) < 2:
            print(f"[viewer] need kept snapshots in {snaps_dir}: train with --live-every N --live-keep"); return
        print(f"[viewer] rendering {len(files)} snapshots from {snaps_dir} ...")
        for n, name in enumerate(files, 1):
            snap = load_snapshot(os.path.join(snaps_dir, name))
            if snap is None:
                continue
            draw_snapshot(snap); add_timelapse_frame()
            if n % 50 == 0:
                print(f"  {n}/{len(files)}")
        save_timelapse()
        return

    trail, last_mtime = [], None
    t_start, last_note = time.time(), 0.0
    print(f"[viewer] run folder : {run}")
    print(f"[viewer] snapshot   : {snap_path}")
    print(f"[viewer] training must be started with --live-every N on the SAME --run, e.g.\n"
          f"         python scripts/05_refine.py --run {a.run} --live-every 1")
    if os.path.exists(snap_path):
        age = time.time() - os.path.getmtime(snap_path)
        print(f"[viewer] found a snapshot, {age/60:.1f} min old"
              + ("  (old: is training still running with --live-every?)" if age > 600 else ""))
    try:
        while True:
            mt = os.path.getmtime(snap_path) if os.path.exists(snap_path) else None
            if mt is None or mt == last_mtime:
                if mt is None and time.time() - last_note > 5:
                    waited = time.time() - t_start
                    show_waiting(f"Waiting for the first training snapshot ({waited:.0f} s)\n\n{snap_path}\n\n"
                                 f"Start training with --live-every N on --run {a.run}, e.g.\n"
                                 f"python scripts/05_refine.py --run {a.run} --live-every 1")
                    if time.time() - state.get("last_print", 0) >= 30:
                        print(f"[viewer] still waiting for {snap_path} ({waited:.0f} s)")
                        state["last_print"] = time.time()
                    last_note = time.time()
                t_end = time.time() + a.interval     # stay responsive: rotate, keys, clip frames
                while time.time() < t_end:
                    pump(min(0.1, 1.0 / a.clip_fps))
                    if last_mtime is not None and not a.save:
                        capture()
                continue
            last_mtime = mt
            snap = load_snapshot(snap_path)
            if snap is None:
                continue
            miss = draw_snapshot(snap)
            add_timelapse_frame()
            capture() if a.save or a.clip_on_exit else None
            if a.save:
                fig.savefig(os.path.join(live, "live.png"), dpi=110)
                print(f"step {snap['step']}: median miss {np.median(miss)/1e3:,.0f}k km -> live/live.png")
            else:
                fig.canvas.draw_idle(); pump(0.05); capture()
                print(f"[viewer] {snap['stage']} step {snap['step']}: median miss of the shown flights "
                      f"{np.median(miss)/1e3:,.0f}k km")
            if a.replay:
                if not a.save:
                    plt.show()
                break
    except KeyboardInterrupt:
        pass
    if a.clip_on_exit:
        save_timelapse()
        save_clip()


if __name__ == "__main__":
    main()

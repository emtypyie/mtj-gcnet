-- Pandoc Lua filter for the IEEEtran build (32_build_paper_latex.py):
-- longtable does not work in two-column mode, so each table becomes a float
-- with a tabularx body. Wide tables (4+ columns or long cells) span both columns.
local function cell_latex(cell)
  local s = pandoc.write(pandoc.Pandoc(cell.contents), 'latex')
  return (s:gsub('\n+$', ''):gsub('\n', ' '))
end

function Table(tbl)
  local ncol = #tbl.colspecs
  local rows, maxlen = {}, 0
  local function add_row(row, bold)
    local cells = {}
    for _, c in ipairs(row.cells) do
      local t = cell_latex(c)
      maxlen = math.max(maxlen, #pandoc.utils.stringify(c.contents))
      if bold then t = '\\textbf{' .. t .. '}' end
      table.insert(cells, t)
    end
    table.insert(rows, table.concat(cells, ' & ') .. ' \\\\')
  end
  for _, r in ipairs(tbl.head.rows) do add_row(r, true) end
  local nhead = #rows
  for _, b in ipairs(tbl.bodies) do for _, r in ipairs(b.body) do add_row(r, false) end end
  local cap = pandoc.write(pandoc.Pandoc(tbl.caption.long), 'latex'):gsub('\n+$', ''):gsub('\n', ' ')
  cap = cap:gsub('^%\\emph{(.*)}$', '%1'):gsub('^TABLE [IVX]+%. ', '')
  local wide = ncol >= 5 or maxlen > 45
  local env = wide and 'table*' or 'table'
  local spec = 'l' .. string.rep('>{\\raggedright\\arraybackslash}X', ncol - 1)
  local out = {'\\begin{' .. env .. '}[!t]', '\\centering\\footnotesize', '\\caption{' .. cap .. '}',
               '\\begin{tabularx}{' .. (wide and '\\textwidth' or '\\columnwidth') .. '}{' .. spec .. '}', '\\toprule'}
  for i, r in ipairs(rows) do
    table.insert(out, r)
    if i == nhead then table.insert(out, '\\midrule') end
  end
  table.insert(out, '\\bottomrule')
  table.insert(out, '\\end{tabularx}')
  table.insert(out, '\\end{' .. env .. '}')
  return pandoc.RawBlock('latex', table.concat(out, '\n'))
end

#set document(title: title, author: "Непушкин Федор Александрович")
#set page(paper: "a4", margin: (left: 29mm, right: 20mm, top: 22mm, bottom: 22mm),
  footer: context if counter(page).get().first() > 1 { align(center, counter(page).display()) })
#set text(font: "Libertinus Serif", size: 13pt, lang: "ru")
#set par(justify: true, leading: .65em, spacing: .85em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set text(size: 17pt)
#let cap(body) = block(above: 5pt, below: 5pt, text(size: 10.5pt, body))
#let grid(widths, heads, rows) = {
  set text(size: 10.5pt)
  table(columns: widths, align: (x,y) => if x == 0 { left } else { center },
    stroke: none, inset: (x: 4pt, y: 5pt), table.hline(stroke: .7pt),
    table.header(..heads.map(h => strong(h))), table.hline(stroke: .45pt),
    ..rows.flatten(), table.hline(stroke: .7pt))
}
#let structural(body, listed: true) = align(center, heading(numbering: none, outlined: listed, body))
#align(center)[Санкт-Петербургский государственный университет]
#v(1fr)
#align(center)[#text(size: 19pt, weight: "bold")[ОТЧЁТ]
#v(3mm)
по индивидуальному заданию курса «Машинное обучение»#linebreak()
Задание #number. Вариант #variant
#v(8mm)
#text(size: 17pt, weight: "bold")[#title]]
#v(20mm)
#align(right)[Выполнил студент группы 23.Б12-мм#linebreak()
Непушкин Федор Александрович]
#v(1fr)
#align(center)[Санкт-Петербург#linebreak()2026]
#pagebreak()



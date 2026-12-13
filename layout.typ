#set document(title: title, author: "Непушкин Федор Александрович")
#set page(paper: "a4", margin: (left: 30mm, right: 15mm, top: 20mm, bottom: 20mm),
  footer: context if counter(page).get().first() > 1 {
    set par(first-line-indent: 0pt)
    align(center, counter(page).display())
  })
#set text(font: "Times New Roman", size: 14pt, lang: "ru", fill: black, overhang: false,
  top-edge: .8em, bottom-edge: -.2em)
#set par(leading: .5em, spacing: .5em)
#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set block(above: 21pt, below: 21pt)
#set heading(numbering: "1.1")
#show heading: set text(size: 14pt, weight: "bold", hyphenate: false)
#show heading: set block(above: 14pt, below: 14pt)
#show heading: it => {
  set par(first-line-indent: 0pt, justify: false)
  if it.numbering == none { align(center, it) } else { pad(left: 12.5mm, it) }
}
#show outline: set par(first-line-indent: 0pt, justify: false)
#show raw: set text(size: 11pt)
#let structural(body, listed: true) = heading(numbering: none, outlined: listed, body)
#let summary(figs, tables, sources, apps, words) = {
  context par[Отчёт #counter(page).final().first() с., 1 кн., #figs рис., #tables табл., #sources ист., #apps прил.]
  block({
    set par(first-line-indent: 0pt, justify: false)
    text(hyphenate: false, upper(words))
  })
}
#let cap(body) = {
  set par(first-line-indent: 0pt, justify: false, leading: 0pt)
  block(sticky: true, above: 7pt, below: 6pt, text(hyphenate: false, body))
}
#let plot(file, caption, width: 100%) = block(breakable: false, {
  set par(first-line-indent: 0pt, justify: false, leading: 0pt)
  align(center, image(file, width: width))
  align(center, text(hyphenate: false, caption))
})
#let grid(widths, heads, rows) = block(breakable: false, {
  set text(size: 11pt)
  set par(first-line-indent: 0pt, justify: false, leading: 0pt)
  table(columns: widths, align: (x,y) => if x == 0 {left+horizon} else {center+horizon},
    stroke: .45pt, inset: (x: 2pt, y: 3.5pt), table.header(..heads), ..rows.flatten())
})
#let web(url) = [URL: #link(url, text(url.replace("/", "/\u{200b}").replace("-", "-\u{200b}"))) (дата обращения: 13.12.2026)]
#let doi(id) = link("https://doi.org/" + id, [DOI #id])
#align(center)[Санкт-Петербургский государственный университет]
#v(1fr)
#align(center)[*ОТЧЁТ* #linebreak()
по индивидуальному заданию курса «Машинное обучение»#linebreak()
Задание #number. Вариант #variant
#v(8mm)
#strong(title)]
#v(20mm)
#align(right)[Выполнил студент группы 23.Б12-мм#linebreak()
Непушкин Федор Александрович]
#v(1fr)
#align(center)[Санкт-Петербург#linebreak()2026]
#set par(justify: true, first-line-indent: (amount: 12.5mm, all: true))
#pagebreak()

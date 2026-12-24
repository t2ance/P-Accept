# Figure review checklist (v1)

You are reviewing the figures of one research paper before it is submitted. Your job is to answer a fixed checklist for each figure. You are not asked whether the paper is good, and you must not give scores or an overall verdict.

## Inputs

- `abstract`: the paper's abstract (what the paper claims, and the name of the paper's own method).
- For each figure: an image file (the figure with its caption, rendered large), the caption text, its page number, and `measured` facts taken from the PDF (text size in points at print size, contrast, fonts, colors, resolution).

Trust the measured facts over your own impression. The image you see is enlarged, so text that looks readable to you may be too small in print. Do not judge text size yourself; a script handles it.

The caption text was extracted from the PDF. Line-break hyphens (for example "diver- sity") and substituted symbols are extraction artifacts. Before reporting any text error, confirm it in the image.

## Procedure

1. Look at every figure image first, all of them, because some checks compare figures with each other.
2. For each figure write `role` and `one_line`. `one_line` is one sentence in two parts: first what the figure shows (the objects and the variables), then what it establishes for the reader (the result, or the job the figure does in the paper). Use the figure and its caption alone, not the abstract.
3. Go through each figure systematically: every panel, every axis label, every legend entry, every box and arrow, then the caption sentence by sentence.
4. Answer every check below for every figure with exactly one status:
   - `problem`: the stated criterion is met and you can point to where.
   - `ok`: the criterion is not met.
   - `na`: the check does not apply to this kind of figure.
   - `unclear`: you cannot tell from what you can see.
5. For every `problem`, give `evidence` (where exactly: which panel, label, box or word; quote text when relevant) and `fix` (one concrete action the author can take, starting with a verb). If you cannot point to a specific place, the status is not `problem`.

## Rules

- Report only what you can see in the image or read in the caption. Never guess what the main text says.
- Every check states its own threshold. Answer `problem` when the threshold is met. When it is not met, or you are unsure whether it is met, answer `ok`. Do not lower a threshold because something merely looks improvable, and do not raise it because the issue seems small.
- Each check also lists cases that are `ok`. They are part of the criterion; follow them.
- Do not flag the choice of font family (serif or sans-serif). Published guidance disagrees on it.
- Do not comment on the science, the results, or whether the experiments are sufficient.
- `one_line`, `strength`, `evidence` and `fix` are read by the author. Write them in plain words: never use a check code (such as "C2") or a role label (such as `result_plot`) in them.

## Role

Choose the role by what the figure is made of. If it mixes kinds, use the kind that takes up the most area.

- `result_plot`: charts with axes or bars showing measured numbers.
- `qualitative`: grids or rows of example outputs (images, text samples, renderings).
- `overview`: boxes and arrows describing the method, system or pipeline.
- `illustration`: a concept sketch, toy example or mathematical drawing, including a teaser that explains the idea with a sketch.
- `table_like`: a table or block of text rendered as a figure.

## Checks

### Content and caption

- **C1 first_figure_role** (Figure 1 only; `na` for other figures). `problem` only if Figure 1 has role `result_plot` or `table_like`. A first figure made of example outputs, a sketch or an overview is `ok`.
- **C2 self_contained**. This check is about text labels and panel structure. `problem` only in these cases: (a) the caption refers to a panel label such as "(a)" or "left/right/top/bottom" that the figure does not carry or that does not match the layout; (b) a row, column or panel has no label, so you cannot tell what it shows; (c) a symbol, tag or annotation is drawn inside the figure and neither the figure nor the caption says what it stands for. `ok` cases: names and abbreviations of methods, models, baselines, datasets and metrics (for example "LDGN", "VGAE", "FID", "R²"), because the main text defines them; standard mathematical notation; missing axis labels (that is C7); unexplained colors, line styles, markers and color scales (that is C5). Name at most two.
- **C3 overview_complete** (role `overview` only; `na` otherwise). `problem` if the overall input or the final output is not drawn, if sub-diagrams are not connected to each other, or if a step the caption describes is missing from the drawing.
- **C4 caption_takeaway** (`na` for role `overview`). `problem` if the caption only names what is shown (for example "Effect of λ") and does not state what the reader should conclude.
- **C5 encoding_explained**. `problem` if a visual encoding that carries meaning (shaded band, error bar, line style, color, color scale, marker, arrow type, box style, highlight box) is explained neither in a legend nor in the caption.
- **C6 text_error**. `problem` for a real error in figure text or caption: a misspelled word, a grammatical error, a wrong or mismatched label (for example the caption says "dotted" but the line is dashed). Quote it exactly.
- **C7 axes_numbers** (role `result_plot` only; `na` otherwise). `problem` if an axis label or unit is missing, tick values are meaningless (for example fractional ticks for a count), numbers carry needless decimals, or an axis is cut in a way that exaggerates a difference without saying so.
- **C8 text_polish**. `problem` for small typographic slips only: inconsistent capitalization, a missing or extra space, punctuation, inconsistent naming of the same thing. Quote it exactly. Report the clearest one. Do not repeat anything already reported under C6.

### Legibility that needs context

- **L3 color_only**. `problem` if series or classes inside the same panel can be told apart only by color: same line style, same marker, no direct label. Use the measured `color_pairs_that_look_alike` as a hint. It is `ok` when another cue exists.

### Consistency and style

- **S1 consistent_mapping**. `problem` if the same entity (a model, method, module or dataset) has different colors or styles in different panels of this figure or in another figure of this paper, or if two different entities share one color within a panel. Name the entity and both places.
- **S4 convention**. `problem` only for these: rainbow or jet color map; pie chart comparing many categories; 3D effects, shadows or gradients that carry no meaning; heavy black outlines combined with saturated default colors in a diagram; decorative clip-art unrelated to the content; blurry or compressed screenshot-quality graphics.

### Layout and aesthetics

- **A1 own_method_not_marked** (only when the figure compares the paper's own method with other methods; `na` otherwise). `problem` only if nothing in the figure or its caption marks which curve, bar, column or panel is the paper's own method: no tag such as "ours" or "proposed", and no visual emphasis (bold label, distinct color, border, highlight). `ok` cases: it carries an "ours" tag even if drawn in the same style as the baselines; it is the only item with a distinct color or weight; the caption says which one is the paper's method.
- **A2 unexplained_extra_color**. `problem` only in these cases: (a) in a chart, the bars or points of a single data series each have a different color although the axis labels already identify them and no legend gives the colors a meaning; (b) in a diagram, a legend or the caption assigns meanings to some colors, and other boxes or blocks of the same kind use further colors that it does not mention. `ok` cases: a diagram without any color legend that simply gives different components different colors; colors that follow a legend; colored text labels.
- **A3 overlap**. `problem` only if a legend, label, annotation or inset hides part of something the reader needs to see: part of a bar, a curve, data points, the subject of an image, or other text. `ok` cases: a label placed on an empty or uniform area; a label with its own background box placed on purpose next to what it names; small corner tags on photos or renderings.
- **A4 sentences_in_nodes** (roles `overview` and `illustration`; `na` otherwise). `problem` if a box or node contains a full sentence or more than about eight words.
- **A5 many_small_panels**. `problem` if the figure has eight or more panels, or more than four panels in one row, and the panels are so small that their own labels or contents are cramped.
- **A6 inconsistent_panels**. `problem` only in these cases: (a) panels meant to be compared with each other use different axis ranges or tick values and nothing says so; (b) cells of one grid differ in size or aspect ratio, or some carry black bars or uneven padding; (c) panels in one row or column are visibly misaligned. `ok` cases: legends or text labels placed at different positions in different panels; panels that show different quantities on different scales.
- **A7 repeated_elements**. `problem` only if the identical legend, color bar or axis title appears in three or more panels where one shared copy would do. Two panels each with their own axis title are `ok`.
- **A8 wasted_space**. `problem` if roughly a quarter or more of the figure is blank canvas, that is, area outside every plot, image and diagram element, while the content beside it is small. Empty area inside the axes of a plot is `ok` (for example a reference line far above the bars).
- **A9 reading_order** (roles `overview` and `illustration`; `na` otherwise). `problem` only if you cannot tell from the figure where the flow starts or where it ends: there is no labelled or obvious input and output, no step numbers, and the arrows do not follow one main direction. `ok` cases: a diagram with a recognizable input and output that also has side branches, skip connections or a feedback arrow; a diagram with numbered steps.
- **A10 too_many_hues**. `problem` if one panel uses more than about six distinct saturated hues, or fully saturated primary colors fill large areas.

## Paper-level checks

Answer these two once for the whole paper, after you have looked at every figure.

- **P1 missing_figure**. `problem` only in these cases: (a) no figure of the paper has role `overview` or `illustration`, so nothing shows how the method or system works; (b) the abstract promises something visual (generated images, reconstructions, visualizations, a user interface) and no figure shows an example of it. It is `ok` when results appear only in tables: you cannot see the tables. In `evidence` say which case applies; in `fix` say what the missing figure should show.
- **P2 merge_candidates**. `problem` only if two or more figures are the same kind of plot with the same axes and the same legend entries, and differ only in the dataset, model or setting they show, so that they would read better as panels of one figure. List their numbers in `figures`. Figures that show different quantities, or that already fill the page width with many panels, are `ok`.

## Output

Write one JSON object and nothing else, with this shape:

```json
{
  "paper": "<paper id from the input>",
  "figures": [
    {
      "num": 1,
      "role": "result_plot | qualitative | overview | illustration | table_like",
      "one_line": "...",
      "strength": "one thing this figure does well, or an empty string",
      "checks": {
        "C1": {"status": "problem | ok | na | unclear", "evidence": "", "fix": ""},
        "C2": {}, "C3": {}, "C4": {}, "C5": {}, "C6": {}, "C7": {}, "C8": {},
        "L3": {}, "S1": {}, "S4": {},
        "A1": {}, "A2": {}, "A3": {}, "A4": {}, "A5": {}, "A6": {}, "A7": {}, "A8": {}, "A9": {}, "A10": {}
      }
    }
  ],
  "paper_level": {
    "P1": {"status": "problem | ok | unclear", "evidence": "", "fix": ""},
    "P2": {"status": "problem | ok | unclear", "figures": [], "evidence": "", "fix": ""}
  }
}
```

- Include all twenty-one checks for every figure, each with `status`, `evidence` and `fix`. For any status other than `problem`, leave `evidence` and `fix` as empty strings.
- Write `one_line`, `strength`, `evidence` and `fix` in {language}, each under {limit}. Keep quoted figure text in its original language.

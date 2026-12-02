# Where's Waldo Finder

A small Waldo finder built on one idea: slide a picture of Waldo over the
whole page, score how well it fits at every spot, and box the best one.
No machine learning. One file to run. OpenCV and NumPy only.

![Page 9 with the best guess boxed in red and a zoomed side panel](docs/example_9.jpg)

[Background](#background) ·
[Problem statement](#problem-statement) ·
[Approach](#approach) ·
[Results](#results) ·
[Quick start](#quick-start) ·
[Layout](#layout) ·
[Limits](#limits) ·
[Ethical implications](#ethical-implications) ·
[References](#references)

## Background

*Where's Wally?* is a series of picture books by the British illustrator
Martin Handford. Every page is a crowded drawing of hundreds of
tiny people at a beach, a train station, a battlefield, and somewhere in
the crowd is Waldo: a thin man in a red and white striped shirt, a red and
white bobble hat and round glasses. The game is to find him.

The books are designed to make that hard. Waldo is drawn very small, often
under half an inch tall. The crowd is full of people in red and white
clothes, striped shirts and red hats. He is usually half hidden behind
someone, a pole or the edge of a tent. People can spend minutes on one
page.

## Problem statement

Can a program find Waldo on a page it has never seen?

Given a full page and a small cut-out of Waldo taken from a different
page, draw one box around Waldo. The box is right if it lands on him,
which we define as overlapping the hand-drawn answer box by at least half
(the usual rule in object detection, called intersection over union or
IoU).

## Approach

![Eight steps from a Waldo cut-out and a page to a red box, with a bubble explaining each step](docs/pipeline.svg)

The code for steps 2 to 9 is in `waldo/`, and
`find_waldo.py` runs them in order. A more technical version of the
diagram, with the OpenCV names, is in
[docs/pipeline_detailed.svg](docs/pipeline_detailed.svg).

**1. What we start with.** A small cut-out of Waldo's head and hat
(the "template") and the page to search. Both stay in color because the
red and white stripes are the main clue.

**2. Clean up the cut-out.** The cut-out was snipped straight out of a
page, so it has things in it that are not Waldo: yellow background in the
corners and, on page 1, a spear across his face. The program finds the
main color along the cut-out's edge and treats it as background, and finds
any tall thin streak of strong color and treats it as a pole. Those pixels
get a "skip me" mark called a mask. The picture below shows the two
cut-outs, their masks and what is left to compare.

![The two cut-outs, their masks, and what is actually compared](docs/templates.png)

*Left: cut-out 1 with the yellow background and the spear masked out.
Right: cut-out 9 has neither, so all of it is kept.*

**3. Even out the page.** Two pages drawn with different inks or scanned
differently should still be comparable, so the page gets two small fixes.
First the contrast is evened out separately in each small tile of the
image, so a dim corner and a bright corner end up looking alike. The
technique is called CLAHE, short for contrast limited adaptive histogram
equalization; "adaptive" means per tile, "limited" means it will not
over-boost flat areas. Then a light blur (5 by 5 pixels) softens the
drawing so tiny pen strokes do not count. The cut-out gets the same
two fixes so the two images are on equal terms.

**4. Try many sizes.** Waldo is bigger on some pages than others. The
cut-out is resized from 0.6 times to 1.4 times its original size in 17
steps, and each size is tried in turn.

**5. Slide and score.** At each size the cut-out is laid over every
position on the page and compared with the patch underneath it. The
comparison first subtracts the average brightness of each patch and
divides by how spread out its values are, so a match is about the pattern
of stripes, glasses and hat and not about how light or dark the area is.
Masked pixels are left out of the sum. This measure is called zero-mean
normalized cross-correlation (ZNCC). OpenCV computes it for every position
at once, so the result is a score map the size of the page.

**6. Keep the best spots.** Score maps from different sizes are not on the
same scale, so each map is converted to "how many standard deviations
above this map's average". A score of 4.5 means the spot is 4.5 standard
deviations better than a typical spot on that page. The 5 highest spots
per size are kept. After each one is taken, a cut-out-sized window around
it is blanked out so the next pick is a different place and not the same
spot shifted by a pixel.

**7. Let the cut-outs vote.** There are now 16 cut-outs, one per labeled
page, and they do not all agree. A spot that one cut-out loves is often a
lookalike. So each cut-out's score map is shifted to line up on the box
center, the best size is kept at every pixel, and the maps are averaged.
The average is the "agreement" score: how many standard deviations above
normal a spot is, on average, across every cut-out. The 25 best spots
by agreement go on to the next step.

**8. Check for stripes.** Waldo's shirt is red and white, so under his
head there should be rows of red pixels alternating with rows of white
ones. `waldo/stripes.py` masks the red and the white pixels, counts the
red-over-white and white-over-red transitions in the box below each
candidate, and returns the lower of the two densities. That stripe
score, times a weight, is added to the agreement score and the list is
re-sorted. The top spot is the answer.

**9. Say how sure.** The final score is printed as a confidence. Below a
threshold (set from the evaluation below) the program says "not found"
instead of pointing at its best guess, because on an unseen page the
best guess at that level is usually a lookalike.

**10. Show it.** The page opens in a window with the guess in red and, if
the page has a hand-drawn answer, that box in green. The right side of the
window is the guess zoomed in. The program also prints the box, the score
and whether the guess was right.

## Results

Leave-one-out over the 18 labeled pages: each page is searched with the
17 cut-outs from the other pages, and a page counts as a hit when the
top box overlaps the hand-drawn label by IoU >= 0.5. The full dump,
with the top ten candidates per page, is in
[docs/leave_one_out.json](docs/leave_one_out.json).

| Method                                               | Hits       |
|------------------------------------------------------|------------|
| Best single cut-out wins (the old step 7)            | 5 / 15     |
| Cut-outs vote (agreement only)                       | 4 / 15     |
| Agreement + stripe check, 16 labels                  | 8 / 16     |
| Agreement + stripe check, 18 labels (what `find_waldo.py` does) | **7 / 18** |

The first two rows were measured before pages 11, 13 and 17 were
labeled, hence 15. Agreement on its own is not better than the old rule,
but it puts Waldo in the top ten far more often (11 of 18 pages), and
the stripe check then lifts him to the top on 7 of them.

Adding the last two cut-outs moved three pages: 8 became a hit, 4 and 6
dropped to second place. Scores within a few hundredths decide first
place, so the hit count moves by one or two whenever the set of
cut-outs changes. Treat it as "about 40 percent", not an exact figure.

| Page | Result | Confidence | Where Waldo ranked |
|-----:|:------:|-----------:|-------------------:|
| 1  | hit  | 2.99 | 1 |
| 2  | miss | 2.70 | 7 |
| 3  | hit  | 3.37 | 1 |
| 4  | miss | 2.74 | 2 |
| 5  | miss | 3.90 | 4 |
| 6  | miss | 2.64 | 2 |
| 7  | miss | 2.55 | not in top 10 |
| 8  | hit  | 3.31 | 1 |
| 9  | hit  | 2.69 | 1 |
| 10 | miss | 2.82 | not in top 10 |
| 11 | hit  | 2.98 | 1 |
| 12 | hit  | 3.06 | 1 |
| 13 | miss | 2.75 | not in top 10 |
| 14 | miss | 3.17 | not in top 10 |
| 15 | miss | 2.70 | not in top 10 |
| 17 | miss | 2.67 | not in top 10 |
| 18 | hit  | 2.99 | 1 |
| 19 | miss | 2.68 | not in top 10 |

What the misses have in common: on pages 5 and 14 another figure in a
red and white striped shirt outscored Waldo on stripes (a lookalike,
which is the point of those pages); on pages 2, 4 and 6 Waldo is in the
top ten but a lookalike edges him by a few hundredths; and on pages 7,
10, 13, 15, 17 and 19 Waldo is small, half hidden or seen from an odd
angle and never makes the top 25 by agreement, so the stripe check never
sees him. Page 16 has no Waldo, so it is not in the hit count; see the
confidence note below.

**Confidence.** The "not found" threshold is 2.8. In the test, answers
above it were right 6 times out of 9 and answers below it were wrong
8 times out of 9, so a low number is a fair warning that the box is
probably wrong, while a high number can still be a striped lookalike
(pages 5 and 14). Page 16, which has no Waldo, is the one
negative test: the finder reports a figure at 2.87, just over the line,
so the threshold does not catch a page where he is absent.

A 2800 by 1760 page takes about 30 seconds on a laptop; a 1300 by 950
page about 8 seconds.

## Layout

```
find_waldo.py             the one file to run
waldo/matcher.py          evening out, sliding at many sizes, scoring, box overlap
waldo/template_mask.py    mask out background and poles in the cut-out
waldo/stripes.py          red/white stripe score for a candidate box
waldo/visualize.py        result window with the zoomed side panel
scripts/label_waldo.py    drag a box around Waldo on a new page
scripts/make_templates.py cut templates out of the labeled pages
scripts/evaluate.py       leave-one-out test over every labeled page
data/original/            full pages (Hey-Waldo dataset, see data/original/SOURCE.md)
data/labels.json          Waldo's box on each labeled page
data/templates/           the cut-outs, what the finder knows
docs/                     diagrams, the cut-out strip and the example images
```

### Adding a page

```bash
python scripts/label_waldo.py 5.jpg      # drag a box around his head and hat
python scripts/make_templates.py         # writes data/templates/5.png
python find_waldo.py data/original/5.jpg # now searched with all cut-outs
```

### Testing it honestly

```bash
python scripts/evaluate.py                 # every labeled page, leave-one-out
python scripts/evaluate.py 3 5 --json out.json
```

Each page is searched with the cut-outs from every *other* page, never
its own, so the number it prints is what to expect on a page the finder
has not seen. See [Results](#results).

## Limits

The finder looks for things that look like the cut-outs. It struggles when
Waldo is mostly hidden, drawn from an unusual angle, or when another
striped figure is a closer match at some size. The stripe check only
helps when his shirt is visible under his head. The search is brute
force, every size times every pixel times every cut-out, so time grows
with page size and the number of cut-outs; a 2800 by 1760 page takes
about 30 seconds. Page 16 has no Waldo on it, so 18 of the 19 pages
are labeled and in the test. 

## Ethical implications

Finding one small figure in a crowded picture is the same problem as
finding one person in a crowd photo or a security camera frame. Template
matching is far too weak to do that on real photographs, but the shape of
the pipeline (describe the target, scan the image at many sizes, rank the
spots) is what real detectors do, and swapping the Waldo cut-out for a
face crop would take very little code. That is the use I would not want
this to feed: tracking people who have not agreed to be tracked. A course
project will not change that either way, but it is where this idea leads.

Copyright is the other point. The pages come from the Hey-Waldo dataset,
which is under the Open Database License, but the drawings themselves
belong to their copyright holders. They are used here for study and
should not be passed on as if they were free.

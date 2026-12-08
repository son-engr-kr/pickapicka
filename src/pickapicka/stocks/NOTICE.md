# Film stock tables

Baked by tools/film_stocks/bake.py from datasheet curves copied from spectral_film_lut.
Its notice and licence, which apply to the data these tables were computed from:


The tables in `data/` were copied by `extract.py` from spectral_film_lut
(https://github.com/JanLohse/spectral_film_lut, commit 6b3d4e1f5c86707ee5b2bfaeec0f95a0506bd21b):
the spectral sensitivities, characteristic curves and spectral densities of
Kodak Professional Portra 160, 400 and 800, Kodak Gold 200, Kodak Professional
Ektar 100 and Kodak Professional Endura Premier paper, digitized from the
manufacturers' datasheets, and the Status A and Status M spectral products of
ANSI/ISO 5-3. The grain tables were not copied.

The grain curves are not from spectral_film_lut. `bake.py` holds them: rms
granularity against density for each record of Kodak VISION3 50D
(H-1-5203t), 200T (H-1-5213t) and 500T (H-1-5219t), read from those sheets'
charts (about 5 % accurate). They stand in for the still stocks, whose sheets
give no granularity, each stock taking the VISION3 nearest its speed. The
stocks are scaled against each other by the Print Grain Index on their own
sheets (8x10 in from 35 mm) through an 80 log10 law, the grain ruler Kodak's
patent US 5,629,769 reports; Kodak does not say PGI follows it, so that step
is an assumption.

Checked against the datasheets (research brief, 2026-12-07): the Portra 400
(E-4050) and Gold 200 (E-7022) curves within 0.005 density, their sensitivity
peaks within about 2 nm, and Endura Premier (E-4070). The other three stocks
pass the ISO 5800 speed check from their curves but were not traced against
their sheets.

`bake.py` also uses colour-science (BSD-3-Clause) at bake time for the
Mallett and Yuksel sRGB basis, the CIE illuminants and observer; the app does
not ship or import it.

Kodak, Portra, Gold, Ektar and Endura are trademarks of their owners. The
stocks the app shows carry neutral names and are not those products.

The licence of spectral_film_lut follows.

---

MIT License

Copyright (c) 2026 Jan Lohse

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

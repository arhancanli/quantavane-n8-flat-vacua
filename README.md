# Flat vacua of maximal supergravity with two SO(3,1) factors: moduli, tachyons and the one-loop vacuum energy

**Arhan Canli** (Quantavane). Preprint, version 1.0, 24 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed.

Some gaugings of maximal supergravity in four dimensions have classical vacua with zero vacuum energy and no supersymmetry left. The one-loop correction to the energy of such a vacuum is finite, and in all known examples it is negative. A general proof was asked for by Dall'Agata and Zwirner in 2012. This paper lists the flat vacua without tachyon in one symmetry sector, and studies a family of vacua in which the usual argument for the sign does not work.

## Results
1. **A curve of theories.** There are gaugings with gauge algebra [so(3,1) + so(3,1)] ⋉ R¹⁶ in which the two factors have couplings with angles θ₁, θ₂. They have a flat vacuum with SO(3)×SO(3) symmetry if and only if 1/sin²2θ₁ + 1/sin²2θ₂ = 4. The masses are given by two parameters c₁, c₂ with a ratio between 1/3 and 3. At equal parameters this is the vacuum found by Dall'Agata and Inverso in 2012 and studied by Catino, Dall'Agata, Inverso and Zwirner in 2013.
2. **The symmetric sector.** Flat vacua without tachyon and with an SO(3)×SO(3) symmetry under which the gravitini form two copies of (2,2) are: the Cremmer-Scherk-Schwarz vacuum with four equal masses, the SO(6)×SO(2) symmetric vacua of the SO(6,2) theory with c = 1, and the curve in 1.
3. **Moduli.** The potential on nine moduli of a vacuum on the curve is known in closed form and has a cubic term, so none of these vacua is a local minimum. The flat vacua in this space form, up to the symmetry, one line, and the squared mass operator on it is given for all 2⁸ states. There are tachyons for 0 < |tanh φ| < 2√(c₁c₂)/(c₁+c₂). If c₁ ≠ c₂ the line goes on beyond this interval, and there the vacua are local minima (not strict ones) with all supersymmetry broken and an unbroken U(1)².
4. **One-loop energy.** It is negative at all vacua beyond the interval with tachyons and at its end point. This is computer-assisted, with two programs of different methods. At some of these vacua Str exp(-tM²) takes both signs, so the sign of the energy does not follow from a sign of this function.
5. **Two general statements.** At every flat vacuum one operator built from the fermion shifts generates, with M², the SU(2) of a massive particle on all 2⁸ states. If M² is a sum of squares of generators of a self-conjugate subgroup of U(8), there is no tachyon and the one-loop energy is not positive.

## What was known
- The vacuum with c₁ = c₂ and its theory: G. Dall'Agata, G. Inverso ([arXiv:1211.3414](https://arxiv.org/abs/1211.3414), Section 4); its scalar masses also in A. Borghese, A. Guarino, D. Roest ([arXiv:1302.6057](https://arxiv.org/abs/1302.6057)).
- Its full spectrum, the negative one-loop energy there, its line of moduli and the tachyons on it: F. Catino, G. Dall'Agata, G. Inverso, F. Zwirner ([arXiv:1307.4389](https://arxiv.org/abs/1307.4389), Section 5).
- The angle of a single SO(3,1): [arXiv:1203.6562](https://arxiv.org/abs/1203.6562), [arXiv:1506.01294](https://arxiv.org/abs/1506.01294). Gaugings of SO(3,1)×SO(3,1) with other angles in N = 4: [arXiv:hep-th/0310187](https://arxiv.org/abs/hep-th/0310187).
- The question about the sign: G. Dall'Agata, F. Zwirner ([arXiv:1205.4711](https://arxiv.org/abs/1205.4711)). The sign for M-theory on flat manifolds: M. Aparici, I. Basile, B. Valeixo Bento, M. Montero ([arXiv:2610.27058](https://arxiv.org/abs/2610.27058)).
- The sign for vacua with a torus of rank three or four: [quantavane-n8-vacuum-energy](https://github.com/arhancanli/quantavane-n8-vacuum-energy), version 3.1.1. The invariant tensors of the symmetric sector: [quantavane-four-dimensional-supergravity-de-sitter](https://github.com/arhancanli/quantavane-four-dimensional-supergravity-de-sitter).

The vacua with c₁ ≠ c₂ were not found in the literature that was searched. The search is described in the paper; it is not complete.

## What is not shown
- One loop only, for the fields of the four-dimensional theory. Where there are tachyons the one-loop energy is not defined.
- The local minima keep three moduli, and the negative one-loop energy gives a slope along one of them. They do not survive at one loop.
- The list in 2 is about one embedding of one symmetry group. A list of all flat vacua of these theories is not given.
- A proof by hand of the sign for all mass ratios, and a general proof for all flat vacua.

## Programs
See [`programs/README.txt`](programs/README.txt). The proof of the statement on the one-loop energy depends on one of the two programs `energy_boxes.py` (floating point with error bounds and a padding, not directed rounding) and `energy_integers.py` (integers only). The others are checks. The workflow *Checks* runs all of them.

## Status
Not peer reviewed, and nobody outside the project has checked it. The proofs have not been formalized in a proof assistant. Artificial intelligence was used for assistance. The author takes responsibility for the content.

Text: CC BY 4.0. Programs: MIT License.

Python 3 with numpy and sympy (sympy only for frame.py and elimination.py). Start each program inside this folder, for example
    ./run_and_check.sh python3 energy_integers.py
Every program prints one line that begins with RESULT and ends with code 1 if something is open.

energy_boxes.py     Theorem 4: signs of two functions of two variables, boxes, floating point with error bounds and padding; one control
energy_integers.py  Theorem 4: the same two statements and a slightly larger range, integers of 180 bits; self-test and four controls
                    parts can be run alone: energy_integers.py N | H | V | C
sector.py           Lemma 6: the 28 invariant tensors, the potential and the constraint, exact; one control
line.py             V = 0 and 70 first derivatives of V on the line of moduli, exact (imports sector.py); one control
frame.py            the closed form of V for three moduli, a 12x12 and a 64x64 matrix identity, as polynomial identities; controls
elimination.py      the case p = 0 of Theorem 2 from the potential of Lemma 6 alone, two eliminations; controls
table.py            the list of 256 masses at one point, supertraces, comparison with (5.14), (5.15) of arXiv:1307.4389; controls

The proof of Theorem 4 depends on one of the two programs energy_*.py. The other programs are checks of proofs that are in the paper
or, for sector.py, in the paper on de Sitter vacua cited there.

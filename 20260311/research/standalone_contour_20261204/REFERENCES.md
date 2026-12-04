# Algorithm references and notices

The typed contour, precedence, dominance and bounded beam mechanisms were studied in:

- PackingSolver 0.1.1397, `src/rectangle/tree_search.cpp` and `tree_search.hpp`: type-copy state, uncovered intervals, guide5 and inventory-conditioned dominance.
- TreeSearchSolver, `iterative_beam_search_2.hpp` and `common.hpp`: bounded level queues and history handling.

Upstream projects: https://github.com/fontanf/packingsolver and https://github.com/fontanf/treesearchsolver.

`core.cpp` is a project-written, standard-library-only implementation of this limited geometry/search scope. It includes and links neither upstream project. Studying or reproducing these mechanisms does not establish algorithmic novelty. Reference copyright and permission notices are retained below for provenance; existing third-party notices are not removed or renamed.

## Reference implementation notices

MIT License

Copyright (c) 2020 Florian Fontan (PackingSolver)

Copyright (c) 2021 Florian Fontan (TreeSearchSolver)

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

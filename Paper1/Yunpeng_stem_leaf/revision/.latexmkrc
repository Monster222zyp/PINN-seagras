# Build directory convention:
#   latexmk -pdf -output-directory=build <file>.tex    (or LaTeX Workshop, whose
#   default outDir is %DIR%/build)
# All artifacts (aux/log/pdf/...) land in ./build/; source directories stay clean.
#
# Note: bibtex resolves the \bibliography{../ref} / \bibliographystyle{../...}
# paths relative to the directory it runs in (./build when -output-directory is
# used). The symlinks ref.bib and elsarticle-harv-nodoi.bst in this directory
# bridge that gap: from build/, "../" points here, and the symlinks reach the
# real files one level up (../ref.bib, ../elsarticle-harv-nodoi.bst).
# BIBINPUTS/BSTINPUTS do NOT work for ".."-style paths (verified), hence symlinks.
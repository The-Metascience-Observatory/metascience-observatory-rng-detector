# Can R's own generators produce the dataset? Searches set.seed(seed); rnorm(3000) for seed 42 and
# seeds 0-100, under every RNGkind x normal.kind, for the first column drawn (Landim head length,
# normal(17.3, 0.65), 77 values) at every offset. Prints each new best match.
# Result (R 4.3.3): best 6 of 77 (chance level). Run:  Rscript r_native_search.R   (~5 min)

d <- read.csv("s1_file.csv", encoding = "UTF-8")
y <- d$Head_Length_cm[d$Breed == "Landim"]          # first column drawn: normal(17.3, 0.65), 77 values
kinds  <- c("Mersenne-Twister", "Wichmann-Hill", "Marsaglia-Multicarry", "Super-Duper",
            "Knuth-TAOCP-2002", "Knuth-TAOCP", "L'Ecuyer-CMRG")
nkinds <- c("Inversion", "Box-Muller", "Kinderman-Ramage", "Ahrens-Dieter", "Buggy Kinderman-Ramage")
best <- 0
for (seed in c(42, 0:100)) for (k in kinds) for (nk in nkinds) {
  suppressWarnings(RNGkind(k, nk, "Rejection"))
  set.seed(seed)
  z <- rnorm(3000)
  for (o in 0:(3000 - 77)) {
    m <- sum(round(17.3 + 0.65 * z[(o + 1):(o + 77)], 2) == y)
    if (m > best) { best <- m; cat(sprintf("seed %d  %s / %s  offset %d: %d of 77\n", seed, k, nk, o, m)) }
  }
}
cat("best match from R's own generators:", best, "of 77\n")

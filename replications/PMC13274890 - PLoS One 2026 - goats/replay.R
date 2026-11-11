# Regenerate the S1 File dataset of PMC13274890 in R, without Python.
#
# The paper says its analysis was run in R (RStudio 2023.06.1). Ordinary R code does not
# produce this dataset: set.seed(42); rnorm(...) under every RNGkind / normal.kind combination
# matches at most 6 of the 77 values in the first column at any offset (chance level).
#
# R *can* reproduce it, but only by imitating NumPy step by step:
#   1. NumPy's np.random.seed(42) initialises the same Mersenne Twister that R uses, but with
#      init_genrand(42), whereas R's set.seed() scrambles the seed first. The script computes
#      init_genrand(42) and loads that state into .Random.seed.
#   2. R's runif() then returns the same 32-bit Mersenne Twister outputs as NumPy, scaled by 2^-32.
#      NumPy's random_sample() combines two outputs into one 53-bit double; so does u53() below.
#   3. NumPy's legacy normal() is the polar Box-Muller method with one cached value; R's
#      "Box-Muller" normal.kind is a different algorithm, so gauss() implements NumPy's.
#   4. np.random.choice(options, n, p) is findInterval(u53(n), cumsum(p)).
#
# Run:  Rscript replay.R     (base R only; exits non-zero if any cell fails to reproduce)

d <- read.csv("s1_file.csv", encoding = "UTF-8", colClasses = "character")

# --- 1. NumPy's MT19937 state for seed 42, loaded into R --------------------------------------
mul32 <- function(a, x) {          # (a * x) mod 2^32 in exact double arithmetic
  ah <- a %/% 65536; al <- a %% 65536
  ((al * x) %% 2^32 + ((ah * x) %% 65536) * 65536) %% 2^32
}
init_genrand <- function(s) {
  mt <- numeric(624); mt[1] <- s
  for (i in 2:624) {
    x <- mt[i - 1]
    x <- x - x %% 4 + bitwXor(as.integer(x %% 4), as.integer(x %/% 2^30))   # x ^ (x >> 30)
    mt[i] <- (mul32(1812433253, x) + (i - 1)) %% 2^32
  }
  mt
}
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
set.seed(1)                                             # creates .Random.seed with the right kind code
mt <- init_genrand(42)
.Random.seed <- c(.Random.seed[1], 624L, as.integer(ifelse(mt >= 2^31, mt - 2^32, mt)))   # mti = 624

# --- 2. NumPy's random_sample(): 53-bit doubles from pairs of 32-bit outputs ------------------
u53 <- function(n) {
  y <- round(runif(2 * n) * 2^32)                       # the raw 32-bit outputs
  a <- y[c(TRUE, FALSE)] %/% 32; b <- y[c(FALSE, TRUE)] %/% 64
  (a * 67108864 + b) / 9007199254740992
}

# --- 3. NumPy's legacy gauss (polar Box-Muller with a cached second value) --------------------
cache <- NULL
gauss <- function() {
  if (!is.null(cache)) { g <- cache; cache <<- NULL; return(g) }
  repeat {
    x1 <- 2 * u53(1) - 1; x2 <- 2 * u53(1) - 1
    r2 <- x1 * x1 + x2 * x2
    if (r2 < 1 && r2 != 0) break
  }
  f <- sqrt(-2 * log(r2) / r2)
  cache <<- f * x1
  f * x2
}
np_normal <- function(mean, sd, n) mean + sd * vapply(seq_len(n), function(i) gauss(), 0)
np_round2 <- function(v) sprintf("%.2f", round(v * 100) / 100)   # np.round(v, 2): rint(v * 100) / 100

# --- the generating recipe (same as replay.py) ------------------------------------------------
N <- c(Landim = 77, "Pafúri" = 60)
traits <- c("Head_Length_cm", "Head_Width_cm", "Ear_Length_cm", "Horn_Length_cm",
            "Withers_Height_cm", "Thoracic_Perimeter_cm", "Body_Length_cm")
table4 <- list(Landim  = list(c(17.3, 0.65), c(11.1, 0.57), c(13.1, 0.52), c(19.2, 0.83),
                              c(58.7, 1.20), c(66.9, 1.25), c(67.3, 1.73)),
               "Pafúri" = list(c(17.4, 0.75), c(11.2, 0.59), c(13.2, 0.49), c(19.0, 0.80),
                              c(58.5, 1.66), c(67.2, 2.27), c(67.1, 6.11)))
gen <- list(Landim = list(), "Pafúri" = list())
for (b in names(N)) for (j in seq_along(traits))
  gen[[b]][[traits[j]]] <- np_round2(np_normal(table4[[b]][[j]][1], table4[[b]][[j]][2], N[[b]]))

categorical <- list(
  list("Landim", "Coat_Colour", c("Spotted/Mixed", "Brown", "Black", "White"), c(0.32, 0.29, 0.24, 0.15)),
  list("Pafúri", "Coat_Colour", c("Spotted/Mixed", "Brown", "Black", "White"), c(0.30, 0.30, 0.20, 0.20)),
  list("Landim", "Facial_Profile", c("Convex", "Concave"), c(0.579, 0.421)),
  list("Pafúri", "Beard_Presence", c("Yes", "No"), c(0.367, 0.633)),
  list("Landim", "Beard_Presence", c("Yes", "No"), c(0.24, 0.76)),
  list("Landim", "Horn_Shape", c("Straight", "Spiral", "Curved"), c(0.368, 0.316, 0.316)),
  list("Landim", "Horn_Orientation", c("Curved backward", "Curved upward", "Lateral"), c(0.368, 0.368, 0.263)),
  list("Pafúri", "Horn_Shape", c("Spiral", "Curved"), c(0.824, 0.176)),
  list("Pafúri", "Horn_Orientation", c("Lateral", "Curved backward"), c(0.824, 0.176)),
  list("Landim", "Hair_Type", c("Short", "Medium", "Long"), c(0.70, 0.25, 0.05)),
  list("Pafúri", "Hair_Type", c("Short", "Medium", "Long"), c(0.60, 0.30, 0.10)),
  list("Landim", "Apparent_Weight", c("Heavy", "Intermediate", "Light"), c(0.22, 0.50, 0.28)),
  list("Pafúri", "Apparent_Weight", c("Heavy", "Intermediate", "Light"), c(0.38, 0.47, 0.15)))
for (cb in categorical) {
  p <- cb[[4]] / sum(cb[[4]])
  cdf <- cumsum(p); cdf <- cdf / cdf[length(cdf)]
  gen[[cb[[1]]]][[cb[[2]]]] <- cb[[3]][findInterval(u53(N[[cb[[1]]]]), cdf) + 1]   # searchsorted(side="right")
}

# --- compare with the published dataset -------------------------------------------------------
ok <- c(numeric = 0, categorical = 0); tot <- ok
for (b in names(N)) {
  pub <- d[d$Breed == b, ]
  for (col in names(gen[[b]])) {
    k <- if (col %in% traits) "numeric" else "categorical"
    ok[k] <- ok[k] + sum(pub[[col]] == gen[[b]][[col]])
    tot[k] <- tot[k] + nrow(pub)
  }
}
cat(sprintf("numeric: %d of %d cells reproduced\ncategorical: %d of %d cells reproduced\n",
            ok[["numeric"]], tot[["numeric"]], ok[["categorical"]], tot[["categorical"]]))
cat(sprintf("\n%d of %d published cells reproduced exactly in R (NumPy's seed-42 stream, rebuilt by hand).\n",
            sum(ok), sum(tot)))
quit(status = if (sum(ok) == sum(tot)) 0 else 1)

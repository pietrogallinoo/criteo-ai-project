# RStudio review recovered from the project chat, including the treatment import fix.
# 1. Use your imported dataset; no rows are removed or changed.
d <- criteo.uplift.v2.1
cat("Rows loaded and retained:", nrow(d), "\n")
stopifnot(nrow(d) > 0)

# 2. Validate treatment and accept imports where the labels are stored as text.
stopifnot("treatment" %in% names(d))
treatment <- as.character(d$treatment)
stopifnot(!anyNA(treatment), all(treatment %in% c("0", "1")))
d$treatment <- as.integer(treatment)

# 3. Identify assignment groups and count their users.
T <- d$treatment == 1
C <- d$treatment == 0
nt <- sum(T)
nc <- sum(C)
stopifnot(nt > 1, nc > 1)
cat("Treated:", nt, " Control:", nc, " Share treated:", nt / nrow(d), "\n")
cat("Assignment grouping:", nrow(d), "before;", nt + nc,
    "after; no observations removed.\n")

# 4. Check feature missingness; stop rather than drop or fill values.
features <- paste0("f", 0:11)
stopifnot(all(features %in% names(d)))
missing <- sapply(d[features], function(x) sum(is.na(x)))
print(missing)
stopifnot(all(missing == 0))
stopifnot(all(sapply(d[features], function(x)
  is.numeric(x) && all(is.finite(x)))))

# 5. Calculate balance using sample SDs and the planned SMD formula.
balance <- do.call(rbind, lapply(features, function(f) {
  x <- d[[f]]
  mt <- mean(x[T]); mc <- mean(x[C])
  st <- sd(x[T]);   sc <- sd(x[C])
  smd <- (mt - mc) / sqrt((st^2 + sc^2) / 2)

  data.frame(feature = f, treated_mean = mt, control_mean = mc,
             treated_SD = st, control_SD = sc, treated_n = nt,
             control_n = nc, SMD = smd, absolute_SMD = abs(smd),
             flagged = abs(smd) > 0.02)
}))
print(balance, row.names = FALSE)

# 6. Proceed only if all SMDs are defined and none exceeds 0.1.
stopifnot(all(is.finite(balance$SMD)), all(balance$absolute_SMD <= 0.1))

# 7. Check both outcomes are numeric 0/1 with no missing values.
outcomes <- c("visit", "conversion")
stopifnot(all(outcomes %in% names(d)))
for (y in outcomes) {
  valid <- is.numeric(d[[y]]) && !anyNA(d[[y]]) &&
    all(d[[y]] %in% c(0, 1))
  cat(y, "binary/no-missing check:", valid, "\n")
  stopifnot(valid)
}

# 8. Count events in each assignment group, using every user.
counts <- data.frame(
  outcome = outcomes, treated_n = nt, control_n = nc,
  treated_events = sapply(outcomes, function(y) sum(d[[y]][T])),
  control_events = sapply(outcomes, function(y) sum(d[[y]][C]))
)
print(counts, row.names = FALSE)
stopifnot(all(counts$control_events > 0), all(counts$treated_events > 0))

# 9. Compute each headline effect directly from the four counts.
for (i in 1:2) {
  et <- counts$treated_events[i]
  ec <- counts$control_events[i]
  pt <- et / nt
  pc <- ec / nc

  # Absolute ITT effect and unpooled 95% CI, in percentage points.
  effect <- 100 * (pt - pc)
  se <- 100 * sqrt(pt * (1 - pt) / nt + pc * (1 - pc) / nc)
  ci <- effect + c(-1, 1) * 1.96 * se

  # Relative lift and its 95% CI, using the log rate ratio.
  lift <- 100 * (pt / pc - 1)
  se_log <- sqrt((1 - pt) / et + (1 - pc) / ec)
  lift_ci <- 100 * (exp(log(pt / pc) + c(-1, 1) * 1.96 * se_log) - 1)

  # Print counts, rates, absolute effect, relative lift and CI verdict.
  cat("\n", outcomes[i],
      if (i == 1) "(primary)\n" else "(secondary)\n")
  cat(sprintf("Treated: %.0f/%.0f = %.4f%%\n", et, nt, 100 * pt))
  cat(sprintf("Control: %.0f/%.0f = %.4f%%\n", ec, nc, 100 * pc))
  cat(sprintf("ITT: %.3f pp; 95%% CI [%.3f, %.3f] pp\n",
              effect, ci[1], ci[2]))
  cat("CI includes zero:", ci[1] <= 0 && ci[2] >= 0, "\n")
  cat(sprintf("Relative lift: %.1f%%; 95%% CI [%.1f%%, %.1f%%]\n",
              lift, lift_ci[1], lift_ci[2]))

  
}

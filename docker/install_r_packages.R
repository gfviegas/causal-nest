# Installs the R packages required by the `cdt` backends used in CausalNest.
#
# This is the single source of truth for the R side of the project. Only the packages `cdt` actually checks for are
# listed; everything else comes in as a dependency:
#
#   pcalg + kpcalg + RCIT -> PC          pcalg    -> GES, GIES, LiNGAM
#   bnlearn               -> GS, *IAMB   sparsebn -> CCDr
#   CAM                   -> CAM         SID      -> SID metric
#
# Live packages come from a dated Posit Package Manager snapshot (prebuilt binaries, same versions on every build).
# Packages that were removed from CRAN are pinned to an exact version in the CRAN archive, which is immutable.
# To upgrade, change CRAN_SNAPSHOT in the Dockerfile and rebuild.

snapshot <- Sys.getenv("CRAN_SNAPSHOT", unset = NA)
if (is.na(snapshot)) stop("CRAN_SNAPSHOT must be set, e.g. 2026-12-01")

codename <- sub("^VERSION_CODENAME=", "", grep("^VERSION_CODENAME=", readLines("/etc/os-release"), value = TRUE))
options(
  repos = c(CRAN = sprintf("https://packagemanager.posit.co/cran/__linux__/%s/%s", codename, snapshot)),
  HTTPUserAgent = sprintf("R/%s R (%s)", getRversion(), paste(getRversion(), R.version$platform, R.version$arch, R.version$os)),
  Ncpus = max(1L, parallel::detectCores()),
  timeout = 600
)

# install.packages() only warns when something fails. Stop instead, so a broken image never gets built.
install <- function(pkgs, ...) {
  install.packages(pkgs, ...)
}
require_installed <- function(names) {
  missing <- setdiff(names, rownames(installed.packages()))
  if (length(missing)) stop("Failed to install: ", paste(missing, collapse = ", "))
}

# pcalg depends on two Bioconductor packages.
install("BiocManager")
BiocManager::install(c("graph", "RBGL"), update = FALSE, ask = FALSE)
require_installed(c("graph", "RBGL"))

live <- c("pcalg", "bnlearn", "SID", "momentchi2")
install(live)

# Dependencies of the archived packages below (repos = NULL does not resolve dependencies).
install(c("energy", "kernlab", "mgcv", "RSpectra", "glmnet", "mboost", "nleqslv", "igraph", "Rcpp", "RcppEigen"))
require_installed(live)

archive <- function(name, version) {
  install(sprintf("https://cran.r-project.org/src/contrib/Archive/%s/%s_%s.tar.gz", name, name, version),
          repos = NULL, type = "source")
  require_installed(name)
}
archive("kpcalg", "1.0.1")
archive("CAM", "1.0")
archive("sparsebnUtils", "0.0.8")
archive("ccdrAlgorithm", "0.0.6")
archive("discretecdAlgorithm", "0.0.7")
archive("sparsebn", "0.1.2")

# Not on CRAN: fork of RCIT adapted by the cdt authors to work with PC. Pinned by commit.
rcit_commit <- "c97f91c03f6a0c741f3f26f399809dde337245c1"
rcit_tar <- file.path(tempdir(), "RCIT.tar.gz")
download.file(sprintf("https://codeload.github.com/Diviyan-Kalainathan/RCIT/tar.gz/%s", rcit_commit), rcit_tar, mode = "wb")
install(rcit_tar, repos = NULL, type = "source")

# Loading is a stronger check than being installed: it catches missing system libraries.
for (p in c("pcalg", "kpcalg", "RCIT", "bnlearn", "sparsebn", "CAM", "SID")) {
  suppressPackageStartupMessages(library(p, character.only = TRUE))
  cat(sprintf("%-10s %s\n", p, as.character(packageVersion(p))))
}

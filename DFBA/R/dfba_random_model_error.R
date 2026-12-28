#' Random Model Error Function
#'
#' Given a single, continuous dependent variable $y$ that is modeled in terms of
#' a set of known continuous predictor variables, the function computes a Bayes
#' factor assessing whether the model-fit residuals are random errors that are
#' not a function of the model-based predictor values.
#'
#' @importFrom stats pbeta rweibull
#'
#' @param x A vector of the model-based predicted $y$ values based on a set of known continuous explanatory variables
#' @param yresid Residuals (i.e., $y_{obs}-x$ where $x$ is a vector of the model-based predicted $y$ values)
#' @param a0 The first shape parameter for the prior beta distribution (default is .5 ; the Jeffreys prior). Must be positive and finite.
#' @param b0 The second shape parameter for the prior beta distribution (default is .5 ; the Jeffreys prior). Must be positive and finite.
#' @param del This quantity is added and subtracted from the mean of the positive residuals to create a *trivial* band for assessing the Bayes factor (default is .025).
#'
#' @return A list containing the following components:
#' @return \item{np}{The number of positive residuals}
#' @return \item{nn}{The number of negative residuals}
#' @return \item{signres}{An ordered list for the signs (p or n) for the residuals\textemdash zeros omitted}
#' @return \item{n10}{The number of cases of a negative sign preceded by a positive sign}
#' @return \item{n11}{The number of cases of a positive sign preceded by a positive sign}
#' @return \item{n01}{The number of cases of a positive sign preceded by a negative sign}
#' @return \item{n00}{The number of cases of a negative sign preceded by a negative sign}
#' @return \item{BFgp}{The Bayes factor for the null hypothesis for a positive residual given that the preceding sign is positive}
#' @return \item{BFgm}{The Bayes factor for the null hypothesis for a positive residual given that the preceding sign is negative}
#' @return \item{BF01}{The overall Bayes factor for the null hypothesis for a positive residual}
#' @return \item{del}{A value added or subtracted to the overall proportion of positive residuals to form a *trivial* null-effect interval for assessing the Bayes factor}
#'
#'
#' @details
#'
#' Sometimes investigators are interested in modeling a continuous dependent
#' variable $y$ as a mathematical function of \emph{known predictor variables}.
#' In this context, a model is fitted to the set of observed $y$ values. From
#' this model-fitting perspective, a standard statistical question arises
#' pertaining to the quality of the model (*i.e.*, the goodness-of-fit of the
#' model). There are frequentist parametric methods for assessing this question.
#' Also, data analysts often examine the residuals of the fit as a function of
#' the predicted $y$ values because a good model is one where the residuals
#' exhibit strictly a random pattern. That is, the residuals plotted as a
#' function of the predicted $y$ should result in what appears to be strictly
#' random fluctuations about a mean error of zero. A pattern to the fit
#' residuals is a strong signal that the model is incorrect because the
#' residuals are carrying information about \emph{both random measurement
#' error and non-random, systematic modeling error}. The \code{dfba\_random\_model\_error()}
#' function computes a Bayesian distribution-free statistical test of the
#' randomness of the model-fit residuals. Given this context, the researcher
#' should already have a mathematical model fitted to a set observed $y$ values
#' before using the \code{dfba\_random\_model\_error()} function.
#'
#' The analysis done by the \code{dfba\_random\_model\_error()} function is a
#' \emph{distribution-free} assessment because it is based on only the signs of
#' residuals rather than the magnitude of the residuals. A residual is the
#' difference between the observed $y$ and the model-predicted $y$. The function
#' assesses whether the conditional probability of a positive residual on order-
#' position $i$ depends on the sign of the residual in order-position $i-1$.
#' To do this analysis, the function first orders all the signed residuals (*i.e.*,
#' the non-zero residuals). From this ordered sequence of signs, the function
#' computes four frequencies that are denoted in coding as \code{n11}, \code{n10},
#' \code{$n00}, and \code{n01}. These respective values are the frequencies for:
#' (a) positive signs in both positions $i-1$ and $i$, (b) a positive sign in
#' position $i-1$ followed by a negative sign for position $i$, (c) negative
#' signs in both positions $i-1$ and $i$, and (d) a negative sign in position
#' $i-1$ followed by a positive sign in position $i$.
#'
#' The software computes the probability for a positive residual for two contexts
#' \textemdash one for the case when there was a positive residual for the
#' preceding order position, and one for the case when the there was a negative
#' residual for the preceding order position. For both cases the prior
#' probability is a beta distribution with shape parameters of $a0$ and $b0$.
#' The posterior probability for the case that follows a preceding positive
#' residual is a beta distribution that has shape parameters of $a0+n11$ and
#' $b0+n10$. The posterior probability for the case that follows a preceding
#' negative residual is a beta distribution that shape parameters of $a0+n01$
#' and $b0+n00$. The \code{dfba\_model\_error()} function computes the Bayes
#' factor for a population null hypothesis that the probability for a positive
#' residual is in a *trivial interval* centered around the mean estimate of
#' $\hat{\phi}_p = \frac{np+a0}{np+nn+a0+b0}$ where $np$ and $nn$ are the
#' respective sample numbers for positive and negative residuals. The null
#' hypothesis interval is $H_0:\,[\hat{\phi}_p - del,\,\hat{\phi}_p+ del]$,
#' where \emph{del} is a function argument with a default value of .025.  For
#' the context of the preceding residual being positive, the Bayes factor in
#' this interval is based on prior beta distribution with the shape parameter of
#' $a0$ and $b0$ and the posterior beta distribution, which has shape parameters
#' of $a0+n11$ and $b0+n10$; this Bayes factor is denoted as $BFgp$.
#'
#' \deqn{\frac{P(H_{0}|D_{gp})}{1-P(H_{0}|D_{gp})} \cdot \frac{P(H_{0})}{1-P(H_{0})}\,}
#'
#' where \deqn{K = \frac{\Gamma(a + b)}{\Gamma(a)\Gamma(b)}.}
#' where $D_{gp}$ denotes the data of $n11$ and $n10$. For the context of the
#' preceding residual being negative, a similar analysis yields
#'
#' \deqn{BFpm = \frac{P(H_{0}|D_{gm})}{1-P(H_{0}|D_{gm})} \cdot \frac{P(H_{0})}{1-P(H_{0})}\,}
#'
#' where $D_{gm}$ denotes the data of $n01$ and $n00$. The overall Bayes factor
#' is given by $BF01=BFgp\cdot Bgm$. A large value for $BF01$ (greater than 1)
#' indicates increased support for the hypothesis that the error is random,
#' whereas a small value for $BF01$ (less than 1) indicates decreased support
#' for the hypothesis that the error is strictly random.
#'
#' @references
#'
#' Chechile, R.A. (2020). Bayesian Statistics for Experimental
#' Scientists: A General Introduction Using Distribution-Free Methods.
#' Cambridge: MIT Press.
#'
#' Jeffreys, H. (1961). Theory of Probability (3rd ed.). Oxford: Oxford
#' University Press.
#'
#' Kass, R. E., & Rafftery, A. E. (1995). Bayes factors. Journal of the American
#' Statistical Association, 90, 773-795.
#'
#' @examples
#'
#' set.seed(291)
#' n <- 40
#' delta <- 99/(n-1)
#' x  <-  seq(1, 100, delta)
#' yt  <- 5 + (8*x) + (.05*x^2)
#' wk <- 1
#' wlambda <- 4
#' woffset <- 4
#' e <- rweibull(n, shape = wk, scale = wlambda) - woffset
#'
#' yobs <- yt+e
#' xp2 <- x^2
#' BK <- lm(yobs~x+xp2)
#' Ex_1 <- dfba_random_model_error(x = BK$fitted.values, yresid = BK$residuals, a0 = .5, b0 = .5, del = .025)
#'
#' @export
dfba_random_model_error <- function(x,
                                    yresid,
                                    a0=.5,
                                    b0=.5,
                                    del=.025){
  # The default for a0 and b0 is called the Jeffreys prior

  if ((any(is.na(x)))| (any(is.na(yresid)))){
    stop("x and yresid must not have any NA values")
  }

  if (!(is.numeric(x)) | !(is.numeric(yresid))) {
    stop("Error: all elements in the x and yresid vectors must be numeric")
  }

  ties <- unique(x[duplicated(x)])
  lt <- length(ties)
  if (!(lt==0)){
    stop("Error: There are duplicate x values detected.\n",
         "Remove duplicates so there is one element for that value.\n",
         "All elements in x must be unique. This also requires that \n",
         "the yresid vector is edited so there is one value for each \n",
         "x element which is the average residual value for that x")
  }

  l1 <- length(x)
  l2 <- length(yresid)
  if (l1!=l2) {
    stop("Error: x and yresid are paired and must have the same length")
  }

  if (a0<=0 |a0==Inf |is.na(a0)|b0<=0|b0==Inf |is.na(b0)){
    stop("Both a0 and b0 must be positive and finite.")
  }

  if ((del<= 0) | (del >.4)){
    stop ("del must be positive and much smaller than .5.")
  }

  resid_mean <- mean(yresid)
  corxy <- cor(x,yresid)

  if (abs(resid_mean > del)){
    cat("mean of the residual is ",resid_mean,"\n")
    cat("Usually the residual mean is near 0 for a good fit","\n")
    cat("For this case, this standard is not achieved","\n")
  }

  if (abs(corxy) > del){
    cat("Correlation of x with yresid is ",corxy,"\n")
    cat("Usually for good fits the residuals have near zero correlation with x","\n")
    cat("For this case, this standard is not achieved","\n")
  }

  np <- sum(yresid > 0)
  nn <- sum(yresid < 0)
  nz <- sum(yresid == 0)

  # following arranges the x,y pairs into a dataframe for increasing x

  QNxy <- data.frame(x, yresid)
  EN <- QNxy[with(QNxy, order(x)),]
  hEN <- EN$yresid
  nnp <- np+nn
  signvec =rep(NA,l1)

  for (j in 1:l1){
    if (hEN[j] > 0) {
      signvec[j]= "p"
    } else if (hEN[j] < 0) {
      signvec[j] = "n"
    } else {
      signvec[j] ="z"
    }
  }

  signres <- c()
  for (j in 1:l1){
    if (signvec[j]=="z") {
      signres = signres
    } else if (signvec[j]=="p") {
      signres = c(signres,"p")
    } else {
      signres=c(signres,"n")
    }
  }

  m <- length(signres)

  n10 <- 0
  n11 <- 0
  n01 <- 0
  n00 <- 0

  for (j in 2:m){
    if ((signres[j-1]=="p") & (signres[j]=="n")){
      n10 = n10+1
    } else if ((signres[j-1]=="p") & (signres[j]=="p")){
      n11=n11+1
    } else if ((signres[j-1]=="n") & (signres[j]=="n")){
      n00=n00+1
    } else {
      n01=n01+1
    }
  }

  pmp <- (np + a0)/(np + nn + a0 + b0)
  p11pos <- pbeta(pmp + del, n11 + a0, n10 + b0) -
    pbeta(pmp - del, n11 + a0, n10 + b0)
  p11pr <- pbeta(pmp + del, a0, b0) -
    pbeta(pmp - del, a0, b0)
  term1BFgp <- p11pos/(1 - p11pos)
  term2BFgp <- (1 - p11pr)/p11pr
  BFgp <- term1BFgp*term2BFgp

  p01pos <- pbeta(pmp + del, n01 + a0, n00 + b0) -
    pbeta(pmp - del, n01 + a0, n00 + b0)
  p01pr <- p11pr
  term1BFgm <- p01pos/(1 - p01pos)
  term2BFgm <- (1 - p01pr)/p01pr
  BFgm <- term1BFgm*term2BFgm
  BF01 <- BFgp*BFgm
  BF10 <- 1/BF01

  cat("Bayes factor for random residuals is ",BF01,"\n")
  cat("Bayes factor for nonrandom residual is ",BF10,"\n")

  outlist <- list(x = x,
                  yresid = yresid,
                  del = del,
                  np = np,
                  nn = nn,
                  signres = signres,
                  n10 = n10,
                  n11 = n11,
                  n01 = n01,
                  n00 = n00,
                  BFgp = BFgp,
                  BFgm = BFgm,
                  BF01 = BF01,
                  a0 = a0,
                  b0 = b0)

}


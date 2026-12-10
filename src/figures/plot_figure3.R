library(ggplot2)

args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[1] else file.path("results", "figures")
d <- read.csv(file.path(out_dir, "figure3_data.csv"), stringsAsFactors = FALSE)
notes <- c("HPI", "Assessment", "Full H&P")
d$x <- match(d$note, notes)

panels <- data.frame(
  id = c("A", "B", "C", "D", "E", "F", "G", "H"),
  onset = rep(c("cos", "hos"), each = 4),
  kind = rep(c("LLM alone", "LLM + DeepAMR"), 4),
  metric = rep(rep(c("AUROC", "AUPRC"), each = 2), 2),
  stringsAsFactors = FALSE
)
ylims <- list(AUROC = c(0.5, 0.9), AUPRC_cos = c(0, 0.5), AUPRC_hos = c(0.2, 0.6))
plotted <- list()

for (i in seq_len(nrow(panels))) {
  p <- as.list(panels[i, ])
  s <- subset(d, onset == p$onset & kind == p$kind & metric == p$metric)
  base <- subset(d, onset == p$onset & kind == "DeepAMR" & metric == p$metric)$mean
  stopifnot(nrow(s) == 12, length(base) == 1)
  plotted[[p$id]] <- cbind(panel = p$id, s, baseline_mean = base)
  lim <- if (p$metric == "AUROC") ylims$AUROC else ylims[[paste0("AUPRC_", p$onset)]]
  title <- paste0(ifelse(p$onset == "cos", "Community-Onset Sepsis", "Hospital-Onset Sepsis"), "\n", p$kind)
  g <- ggplot(s, aes(x = x, y = mean, color = llm)) +
    geom_hline(yintercept = base, color = "red", linetype = "dashed", linewidth = 0.8) +
    annotate("text", x = 3.5, y = base + 0.10 * diff(lim), label = "DeepAMR", hjust = 1,
             color = "red", size = 3, family = "Nimbus Sans") +
    geom_errorbar(aes(ymin = mean - sd, ymax = mean + sd), color = "black", width = 0.05) +
    geom_point(size = 2, shape = ifelse(p$onset == "cos", 16, 17)) +
    scale_x_continuous(breaks = 1:3, labels = notes, limits = c(0.4, 3.6), expand = c(0, 0)) +
    scale_y_continuous(limits = c(lim[1] - 0.02, lim[2] + 0.02), breaks = seq(lim[1], lim[2], 0.1),
                       expand = c(0, 0)) +
    labs(x = "Note Type", y = p$metric, title = title, color = NULL, tag = p$id) +
    theme_classic(base_size = 14, base_family = "Nimbus Sans") +
    theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 14),
          axis.text = element_text(color = "black", size = 14),
          axis.title.x = element_text(margin = margin(t = 12)),
          plot.tag = element_text(face = "bold", size = 16, hjust = 0, vjust = 1),
          plot.tag.position = c(0.015, 0.985),
          legend.key.height = unit(1, "cm"),
          legend.text = element_text(size = 11),
          plot.margin = margin(5.5, 20, 5.5, 5.5, unit = "pt"))
  ragg::agg_png(file.path(out_dir, sprintf("Figure3%s.png", p$id)), width = 971, height = 485, units = "px",
                res = 150)
  print(g)
  dev.off()
}
write.csv(do.call(rbind, plotted), file.path(out_dir, "figure3_plotted_data.csv"), row.names = FALSE)

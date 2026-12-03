# Figure 3, panels A-H, in the style of the original (ggplot2): mean +/- SD over 5 seeds per LLM and note type,
# red dashed line = DeepAMR mean. Input: outputs/figures/fig3_data.csv (from figure3_data.py).
# Run from the repository root with Rscript figures/figure3.R
library(ggplot2)

out_dir <- "outputs/figures"
d <- read.csv(file.path(out_dir, "fig3_data.csv"), stringsAsFactors = FALSE)
notes <- c("HPI", "Assessment", "Full H&P")
d$x <- match(d$note, notes)  # numeric x so the DeepAMR label can sit between categories

# Word's picture numbering is not its displayed A-H order. This map follows
# actual left/right image anchors and panel-letter positions in Figure 3.docx.
panel_map <- read.csv(text = "id,onset,kind,metric
A,cos,LLM alone,AUROC
B,cos,LLM + DeepAMR,AUROC
C,cos,LLM alone,AUPRC
D,cos,LLM + DeepAMR,AUPRC
E,hos,LLM alone,AUROC
F,hos,LLM + DeepAMR,AUROC
G,hos,LLM alone,AUPRC
H,hos,LLM + DeepAMR,AUPRC", stringsAsFactors = FALSE)
panels <- lapply(seq_len(nrow(panel_map)), function(i) as.list(panel_map[i, ]))
recorded <- list()
render_dir <- file.path(out_dir, ".figure3_render")
dir.create(render_dir, recursive = TRUE, showWarnings = FALSE)
# y-axis ranges of the original panels
ylims <- list(AUROC = c(0.5, 0.9), AUPRC_cos = c(0, 0.5), AUPRC_hos = c(0.2, 0.6))

for (p in panels) {
  s <- subset(d, onset == p$onset & kind == p$kind & metric == p$metric)
  base <- subset(d, onset == p$onset & kind == "DeepAMR" & metric == p$metric)$mean
  stopifnot(nrow(s) == 12, length(base) == 1)
  recorded[[p$id]] <- cbind(panel = p$id, s, baseline_mean = base,
                            show_legend = p$id == "B")
  lim <- if (p$metric == "AUROC") ylims$AUROC else ylims[[paste0("AUPRC_", p$onset)]]
  title <- paste0(ifelse(p$onset == "cos", "Community-Onset Sepsis", "Hospital-Onset Sepsis"), "\n", p$kind)
  g <- ggplot(s, aes(x = x, y = mean, color = llm)) +
    geom_hline(yintercept = base, color = "red", linetype = "dashed", linewidth = 0.8) +
    annotate("text", x = 3.5, y = base + 0.10 * diff(lim), label = "DeepAMR", hjust = 1,
             color = "red", size = 3, family = "Nimbus Sans") +
    geom_errorbar(aes(ymin = mean - sd, ymax = mean + sd), color = "black", width = 0.05) +
    geom_point(size = 2, shape = ifelse(p$onset == "cos", 16, 17)) +
    scale_x_continuous(breaks = 1:3, labels = notes, limits = c(0.4, 3.6), expand = c(0, 0)) +
    scale_y_continuous(limits = c(lim[1] - 0.02, lim[2] + 0.02), breaks = seq(lim[1], lim[2], 0.1), expand = c(0, 0)) +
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
  # Word shows the legend only in B, cropping it away in the other panels.
  # Hide those guide grobs while retaining their width, so cropping the original
  # right margin cannot cut through an expanded plotting area.
  ragg::agg_jpeg(file.path(render_dir, sprintf("Figure3%s.jpeg", p$id)),
                 width = 971, height = 485, units = "px", res = 150)
  drawing <- ggplotGrob(g)
  if (p$id != "B") {
    guides <- grep("^guide-box", drawing$layout$name)
    for (j in guides) drawing$grobs[[j]] <- grid::nullGrob()
  }
  grid::grid.newpage()
  grid::grid.draw(drawing)
  dev.off()
}
write.csv(do.call(rbind, recorded), file.path(out_dir, "fig3_plotted_data.csv"), row.names = FALSE)
cat("Rendered Figure 3; run assemble_figure3.py to export cropped panels and complete figure.\n")

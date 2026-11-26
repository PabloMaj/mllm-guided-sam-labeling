import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class ExperimentSummarizer:
    def __init__(self, root_dir: str):
        self.root_dir = Path(root_dir)

    @staticmethod
    def compute_f1(p, r):
        return 0.0 if p + r == 0 else 2 * (p * r) / (p + r)

    @staticmethod
    def extract_n_labels(name):
        m = re.search(r"obj_(\d+)", name)
        return int(m.group(1)) if m else None

    def _collect(self):
        rows = []

        dataset_map = {
            "bee_subset_1": "bee",
            "african-wildlife_buffalo": "buffalo",
            "african-wildlife_elephant": "elephant",
            "african-wildlife_rhino": "rhino",
            "african-wildlife_zebra": "zebra",
            "construction-ppe_vest": "vest",
            "crack-seg": "crack",
            "wheat_arvalis_1": "wheat1",
            "wheat_arvalis_3": "wheat2",
            "wheat_ethz_1": "wheat3",
            "wheat_rres_1": "wheat4",
            "homeobjects_chair": "chair",
            "homeobjects_table": "table",
            "homeobjects_potted_plant": "plant",
            "homeobjects_lamp": "lamp",
        }

        for p in self.root_dir.glob("*/*/obj_*/repeat_*/eval_test/test_metrics.json"):
            parts = p.parts
            dataset, method, obj_dir, repeat = parts[-6], parts[-5], parts[-4], parts[-3]
            n_labels = self.extract_n_labels(obj_dir)

            dataset_mapped = dataset_map.get(dataset, dataset)

            with open(p) as f:
                m = json.load(f)

            prec = m.get("metrics/precision(B)", np.nan)
            rec = m.get("metrics/recall(B)", np.nan)
            ap50 = m.get("metrics/mAP50(B)", np.nan)
            map5095 = m.get("metrics/mAP50-95(B)", np.nan)

            rows.append(
                {
                    "dataset": dataset_mapped,
                    "method": method,
                    "n_labels": n_labels,
                    "repeat": repeat,
                    "precision": prec,
                    "recall": rec,
                    "F1": self.compute_f1(prec, rec),
                    "AP50": ap50,
                    "mAP50-95": map5095,
                }
            )

        for p in self.root_dir.glob("*/*/repeat_*_seed_*/eval_test/test_metrics.json"):
            parts = p.parts
            dataset, method, repeat_dir = parts[-5], parts[-4], parts[-3]

            m_repeat = re.search(r"repeat_(\d+)", repeat_dir)
            repeat = m_repeat.group(1) if m_repeat else repeat_dir

            dataset_mapped = dataset_map.get(dataset, dataset)

            with open(p) as f:
                m = json.load(f)

            prec = m.get("metrics/precision(B)", np.nan)
            rec = m.get("metrics/recall(B)", np.nan)
            ap50 = m.get("metrics/mAP50(B)", np.nan)
            map5095 = m.get("metrics/mAP50-95(B)", np.nan)

            rows.append(
                {
                    "dataset": dataset_mapped,
                    "method": method,
                    "n_labels": "all",
                    "repeat": repeat,
                    "precision": prec,
                    "recall": rec,
                    "F1": self.compute_f1(prec, rec),
                    "AP50": ap50,
                    "mAP50-95": map5095,
                }
            )

        return pd.DataFrame(rows)

    def _aggregate(self, df, group_cols):

        g = (
            df.groupby(group_cols)
            .agg(
                precision_mean=("precision", "mean"),
                precision_std=("precision", "std"),
                recall_mean=("recall", "mean"),
                recall_std=("recall", "std"),
                F1_mean=("F1", "mean"),
                F1_std=("F1", "std"),
                AP50_mean=("AP50", "mean"),
                AP50_std=("AP50", "std"),
                mAP50_95_mean=("mAP50-95", "mean"),
                mAP50_95_std=("mAP50-95", "std"),
                n_repeats=("repeat", "count"),
            )
            .reset_index()
        )

        def rename_method(row):
            method = row["method"].lower()
            n_labels = row.get("n_labels")

            if method == "sam" and n_labels not in [None, "all"]:
                return f"SAM\\_{2 * n_labels}"
            elif method == "weak_yolo_v2" and n_labels not in [None, "all"]:
                return f"PPL\\_{2 * n_labels}"
            elif method == "weak_yolo_al" and n_labels not in [None, "all"]:
                return f"PPL+KCG\\_{2 * n_labels}"
            elif method == "only_labeled" and n_labels not in [None, "all"]:
                return f"base\\_lower_{2 * n_labels}"
            elif method == "standard_yolo":
                return "base\\_upper"
            else:
                return row["method"].replace("_", "\\_")

        g["method"] = g.apply(rename_method, axis=1)

        g["AP50_fmt"] = g.apply(
            lambda row: f"{row['AP50_mean'] * 100:.1f}{{\\scriptsize$\\pm${row['AP50_std'] * 100:.1f}}}", axis=1
        )

        return g

    def summarize(self, average_over_datasets=False):
        df = self._collect()
        if df.empty:
            raise ValueError("No results found.")

        group_cols = ["method"] if average_over_datasets else ["dataset", "method"]

        g = self._aggregate(df, group_cols)

        if not average_over_datasets:
            avg_row = {
                "dataset": "Average",
                "method": "",
                "AP50_mean": df["AP50"].mean(),
                "AP50_std": df["AP50"].std(),
            }
            avg_row["AP50_fmt"] = f"{avg_row['AP50_mean']:.1f} {{\\scriptsize$\\pm$ {avg_row['AP50_std']:.1f}}}"
            g = pd.concat([g, pd.DataFrame([avg_row])], ignore_index=True)

        return g

    def add_average_rows_per_method(self, df_agg):

        methods = df_agg["method"].unique()

        avg_rows = []

        for m in methods:
            df_method = df_agg[df_agg["method"] == m]
            mean_val = df_method["AP50_mean"].mean(skipna=True)
            std_val = df_method["AP50_std"].mean(skipna=True)
            avg_row = {col: "" for col in df_agg.columns}
            avg_row["dataset"] = "Average"
            avg_row["method"] = m
            avg_row["AP50_mean"] = mean_val
            avg_row["AP50_fmt"] = f"{mean_val * 100:.1f}{{\\scriptsize$\\pm${std_val * 100:.1f}}}"
            avg_rows.append(avg_row)

        df_agg = pd.concat([df_agg, pd.DataFrame(avg_rows)], ignore_index=True)
        return df_agg

    def generate_latex_table(self, df, output_file="ap50_table.txt"):
        df_filtered = df[df["method"].str.contains(r"SAM|PPL\\_", regex=True, na=False)]

        methods = df_filtered["method"].unique().tolist()
        datasets = df_filtered["dataset"].unique().tolist()

        header = "Dataset & " + " & ".join(methods) + " \\\\"
        lines = [
            r"\begin{table*}",
            r"  \caption{AP50 (\%) results for the considered datasets and methods. Values are reported as mean $\pm$ std.}",  # noqa: E501
            r"  \label{tab:ap50_results}",
            r"  \centering",
            r"  \begin{tabular}{@{}l" + "c" * len(methods) + "@{}}",
            r"    \toprule",
            f"    {header}",
            r"    \midrule",
        ]

        for ds in datasets:
            row = df_filtered[df_filtered.dataset == ds]
            row_values = []

            # mean AP50 (from AP50_fmt) of every method in this row
            means = []
            for m in methods:
                val_fmt = row[row.method == m]["AP50_fmt"]
                if not val_fmt.empty and val_fmt.values[0] != "-":
                    mean_part = float(val_fmt.values[0].split("{")[0])
                    means.append(mean_part)
                else:
                    means.append(float("-inf"))  # no data, ignored
            best_val = max(means)

            for _i, m in enumerate(methods):
                val_fmt = row[row.method == m]["AP50_fmt"]
                if not val_fmt.empty:
                    val_str = val_fmt.values[0]
                    if val_str != "-" and abs(float(val_str.split("{")[0]) - best_val) < 1e-3:
                        val_str = r"\textbf{" + val_str + "}"
                    row_values.append(val_str)
                else:
                    row_values.append("-")

            lines.append(f"    {ds} & " + " & ".join(row_values) + " \\\\")

        lines.append(r"    \bottomrule")
        lines.append(r"  \end{tabular}")
        lines.append(r"\end{table*}")

        with open(output_file, "w") as f:
            f.write("\n".join(lines))
        print(f"LaTeX table saved to {output_file}")

    def plot_average_ap50(self, df_agg, output_file="average_ap50_plot.png"):

        plt.figure(figsize=(6, 4))

        df_avg = df_agg[df_agg["dataset"] == "Average"]
        print(df_avg)

        # SAM
        df_sam = df_avg[df_avg["method"].str.match(r"SAM\\_(\d+$)")]
        x_sam = []
        y_sam = []
        for m, val in zip(df_sam["method"], df_sam["AP50_mean"]):
            match = re.search(r"SAM\\_(\d+)$", m)
            if match:
                x_sam.append(int(match.group(1)))
                y_sam.append(val * 100)
        plt.plot(x_sam, y_sam, marker="o", linestyle="-", label="SAM-AL")

        # PPL_basic (weak_yolo_v2)
        df_weak = df_avg[df_avg["method"].str.match(r"PPL\\_(\d+$)")]
        x_weak, y_weak = [], []
        for m, val in zip(df_weak["method"], df_weak["AP50_mean"]):
            match = re.search(r"PPL\\_(\d+)$", m)
            if match:
                x_weak.append(int(match.group(1)))
                y_weak.append(val * 100)
        plt.plot(x_weak, y_weak, marker="s", linestyle="-", label="PPL_basic")

        # PPL+KCG (weak_yolo_al)
        df_kcg = df_avg[df_avg["method"].str.match(r"PPL\+KCG\\_(\d+$)")]
        x_kcg, y_kcg = [], []
        for m, val in zip(df_kcg["method"], df_kcg["AP50_mean"]):
            match = re.search(r"PPL\+KCG\\_(\d+)$", m)
            if match:
                x_kcg.append(int(match.group(1)))
                y_kcg.append(val * 100)
        plt.plot(x_kcg, y_kcg, marker="^", linestyle="-", label="PPL+KCG")

        # lower baseline
        print(df_avg)
        df_lower = df_avg[df_avg["method"].str.match(r"base\\_lower_(\d+$)")]
        print(df_lower)
        x_weak = []
        y_weak = []
        for m, val in zip(df_lower["method"], df_lower["AP50_mean"]):
            match = re.search(r"base\\_lower_(\d+$)", m)
            if match:
                x_weak.append(int(match.group(1)))
                y_weak.append(val * 100)
        plt.plot(x_weak, y_weak, marker="s", linestyle="-", label="baseline_lower")

        # upper baseline
        df_std = df_avg[df_avg["method"] == "base\\_upper"]
        if not df_std.empty:
            y_std = df_std["AP50_mean"].values[0] * 100
            plt.axhline(y=y_std, color="firebrick", linestyle="--", label="baseline_upper")

        plt.xlabel("Number of labeled objects (n)")
        plt.ylabel("AP50 (%)")
        # plt.title("Average AP50 by method")
        plt.grid(True)
        plt.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=8)
        plt.tight_layout()
        plt.savefig(output_file, dpi=300)

    # ------------------------------------------------------------------
    # Final article table: AP50(B) for a 160-object labeling budget
    # (80 train + 80 val), across LB/PPL/PPL-KCG/PPL-KD/UTv2/MG-SAM-AL/UB
    # +YOLO, plus zero-shot MG-SAM and MG-GD.
    # ------------------------------------------------------------------

    DATASET_MAP = {
        "bee_subset_1": "bee",
        "african-wildlife_buffalo": "buffalo",
        "african-wildlife_elephant": "elephant",
        "african-wildlife_rhino": "rhino",
        "african-wildlife_zebra": "zebra",
        "construction-ppe_vest": "vest",
        "crack-seg": "crack",
        "wheat_arvalis_1": "wheat1",
        "wheat_arvalis_3": "wheat2",
        "wheat_ethz_1": "wheat3",
        "wheat_rres_1": "wheat4",
        "homeobjects_chair": "chair",
        "homeobjects_table": "table",
        "homeobjects_potted_plant": "plant",
        "homeobjects_lamp": "lamp",
    }

    # display order + task type (OD = object detection, IS = instance segmentation)
    DATASET_ORDER = [
        ("bee", "OD"),
        ("buffalo", "OD"),
        ("chair", "OD"),
        ("crack", "IS"),
        ("elephant", "OD"),
        ("lamp", "OD"),
        ("plant", "OD"),
        ("rhino", "OD"),
        ("table", "OD"),
        ("vest", "OD"),
        ("wheat1", "OD"),
        ("wheat2", "OD"),
        ("wheat3", "OD"),
        ("wheat4", "OD"),
        ("zebra", "OD"),
    ]

    # column key -> (LaTeX header, source)
    #   source "runs"    -> runs/<dataset>/<method>/obj_80/repeat_*/eval_test/test_metrics.json (metrics/mAP50(B))
    #   source "vanilla"  -> runs/<dataset>/<method>/obj_80/repeat_*/eval_test/metrics.json (AP50Box)
    #   source "csv"      -> results_summary_per_run-PPL-KD_UT.csv, n_labels == 160
    ARTICLE_COLUMNS = [
        ("LB+YOLO", r"\makecell{LB\\+YOLO}", "runs", "only_labeled_v2"),
        ("PPL+YOLO", r"\makecell{PPL\\+YOLO}", "runs", "weak_yolo_v2"),
        ("PPL-KCG+YOLO", r"\makecell{PPL-KCG\\+YOLO}", "runs", "weak_yolo_al"),
        ("PPL-KD+YOLO", r"\makecell{PPL-KD\\+YOLO}", "csv", "weak_yolo_kd"),
        ("UTv2+YOLO", r"\makecell{UTv2\\+YOLO}", "csv", "weak_yolo_ub"),
        ("MG-SAM-AL+YOLO", r"\makecell{MG-SAM-AL\\+YOLO}", "runs", "sam"),
        ("UB+YOLO", r"\makecell{UB\\+YOLO}", "runs", "standard_yolo_v2"),
        ("MG-SAM", "MG-SAM", "vanilla", "vanilla_sam"),
        ("MG-GD", "MG-GD", "vanilla", "vanilla_grounding_dino"),
    ]

    # the 5 pseudo-labeling methods compared for bold-best (LB and UB excluded)
    BOLD_GROUP = {"PPL+YOLO", "PPL-KCG+YOLO", "PPL-KD+YOLO", "UTv2+YOLO", "MG-SAM-AL+YOLO"}

    # LB, PPL, PPL-KCG, PPL-KD, UTv2, MG-SAM-AL, UB only (MG-SAM / MG-GD zero-shot columns dropped)
    ARTICLE_COLUMNS_YOLO7 = [c for c in ARTICLE_COLUMNS if c[0] not in ("MG-SAM", "MG-GD")]

    def _collect_runs_for_article(self, obj_dir="obj_80"):
        rows = []
        for p in self.root_dir.glob(f"*/*/{obj_dir}/repeat_*/eval_test/test_metrics.json"):
            dataset, method = p.parts[-6], p.parts[-5]
            dataset = self.DATASET_MAP.get(dataset, dataset)
            with open(p) as f:
                m = json.load(f)
            rows.append({"dataset": dataset, "method": method, "AP50": m.get("metrics/mAP50(B)", np.nan)})

        for p in self.root_dir.glob("*/*/repeat_*_seed_*/eval_test/test_metrics.json"):
            dataset, method = p.parts[-5], p.parts[-4]
            dataset = self.DATASET_MAP.get(dataset, dataset)
            with open(p) as f:
                m = json.load(f)
            rows.append({"dataset": dataset, "method": method, "AP50": m.get("metrics/mAP50(B)", np.nan)})

        for p in self.root_dir.glob(f"*/*/{obj_dir}/repeat_*/eval_test/metrics.json"):
            dataset, method = p.parts[-6], p.parts[-5]
            if method not in ("vanilla_sam", "vanilla_grounding_dino"):
                continue
            dataset = self.DATASET_MAP.get(dataset, dataset)
            with open(p) as f:
                m = json.load(f)
            rows.append({"dataset": dataset, "method": method, "AP50": m.get("AP50Box", np.nan)})

        return pd.DataFrame(rows)

    def _collect_csv_for_article(self, csv_path, n_labels=160):
        df = pd.read_csv(csv_path)
        df = df[df["n_labels"] == n_labels].copy()
        df["dataset"] = df["dataset"].map(lambda d: self.DATASET_MAP.get(d, d))
        df["AP50_mean"] = df["AP50"].str.split("±").str[0].astype(float)
        df["AP50_std"] = df["AP50"].str.split("±").str[1].astype(float)
        return df

    def build_article_stats(self, csv_path, obj_dir="obj_80", n_labels=160, columns=None):
        """Returns stats[dataset][column_key] = (mean_pct, std_pct) or None if missing."""
        columns = columns or self.ARTICLE_COLUMNS
        df_runs = self._collect_runs_for_article(obj_dir=obj_dir)
        runs_agg = df_runs.groupby(["dataset", "method"])["AP50"].agg(["mean", "std"]).reset_index()
        df_csv = self._collect_csv_for_article(csv_path, n_labels=n_labels)

        stats = {}
        for dataset, _ in self.DATASET_ORDER:
            stats[dataset] = {}
            for col_key, _, source, method_key in columns:
                if source in ("runs", "vanilla"):
                    row = runs_agg[(runs_agg.dataset == dataset) & (runs_agg.method == method_key)]
                    if row.empty:
                        stats[dataset][col_key] = None
                    else:
                        stats[dataset][col_key] = (row["mean"].values[0] * 100, row["std"].values[0] * 100)
                else:  # csv
                    row = df_csv[(df_csv.dataset == dataset) & (df_csv.method == method_key)]
                    if row.empty:
                        stats[dataset][col_key] = None
                    else:
                        stats[dataset][col_key] = (row["AP50_mean"].values[0] * 100, row["AP50_std"].values[0] * 100)
        return stats

    @staticmethod
    def _fmt_cell(val, bold=False):
        if val is None:
            return "N/A"
        mean, std = val
        s = f"{mean:.1f}{{\\scriptsize$\\pm${std:.1f}}}"
        return r"\textbf{" + s + "}" if bold else s

    @staticmethod
    def _fmt_rank_cell(val, bold=False):
        if val is None:
            return "N/A"
        mean, std = val
        s = f"{mean:.2f}{{\\scriptsize$\\pm${std:.2f}}}"
        return r"\textbf{" + s + "}" if bold else s

    def _compute_average_row(self, stats, col_keys):
        """Summary row: object detection classes only (crack / IS excluded)."""
        avg_stats = {}
        od_datasets = [d for d, task in self.DATASET_ORDER if task == "OD"]
        for col_key in col_keys:
            means = [stats[d][col_key][0] for d in od_datasets if stats[d][col_key] is not None]
            stds = [stats[d][col_key][1] for d in od_datasets if stats[d][col_key] is not None]
            avg_stats[col_key] = (np.mean(means), np.mean(stds)) if means else None
        return avg_stats

    def _compute_rank_row(self, stats, col_keys):
        """Per-dataset rank (1 = best AP50 mean) of each of the 5 comparable
        YOLO methods (BOLD_GROUP; LB and UB baselines excluded), averaged over
        the object-detection datasets (crack / IS excluded, consistent with
        the AP50 average row). Methods missing for a given dataset are left
        out of that dataset's ranking rather than penalized. Columns outside
        BOLD_GROUP get no rank (None -> "N/A")."""
        od_datasets = [d for d, task in self.DATASET_ORDER if task == "OD"]
        rank_cols = [k for k in col_keys if k in self.BOLD_GROUP]

        ranks_by_col = {col_key: [] for col_key in rank_cols}
        for dataset in od_datasets:
            present = {k: stats[dataset][k][0] for k in rank_cols if stats[dataset][k] is not None}
            if not present:
                continue
            row_ranks = pd.Series(present).rank(ascending=False, method="average")
            for col_key, rank in row_ranks.items():
                ranks_by_col[col_key].append(rank)

        rank_stats = {}
        for col_key in col_keys:
            if col_key not in rank_cols:
                rank_stats[col_key] = None
                continue
            ranks = ranks_by_col[col_key]
            rank_stats[col_key] = (np.mean(ranks), np.std(ranks, ddof=1) if len(ranks) > 1 else 0.0) if ranks else None
        return rank_stats

    @staticmethod
    def _article_colspec(col_keys):
        """Groups columns as: LB alone | BOLD_GROUP methods together | UB alone | any remaining
        (e.g. MG-SAM/MG-GD) together. Reproduces "@{}l|c|ccccc|c|cc@{}" for the full 9-column set."""
        groups, current = [], []

        def flush():
            if current:
                groups.append("c" * len(current))
                current.clear()

        for k in col_keys:
            if k in ("LB+YOLO", "UB+YOLO"):
                flush()
                groups.append("c")
            else:
                current.append(k)
        flush()
        return "@{}l|" + "|".join(groups) + "@{}"

    def generate_article_table(
        self,
        csv_path,
        output_file="ap50_article_table.txt",
        columns=None,
        obj_dir="obj_80",
        n_labels=160,
        total_budget=160,
    ):
        columns = columns or self.ARTICLE_COLUMNS
        stats = self.build_article_stats(csv_path, obj_dir=obj_dir, n_labels=n_labels, columns=columns)

        col_keys = [c[0] for c in columns]
        headers = [c[1] for c in columns]

        lines = [
            r"\begin{table*}",
            r"  \caption{AP50 (\%) results for the considered datasets and methods, assuming a total labeling budget "
            rf"of {total_budget} manually annotated objects across the training and validation sets. Values are reported as mean "  # noqa: E501
            r"$\pm$ std over 3 repeats. OD = object detection, IS = instance segmentation. Among the compared "
            r"label-efficient methods (PPL+YOLO, PPL-KCG+YOLO, PPL-KD+YOLO, UTv2+YOLO, and MG-SAM-AL+YOLO), the "
            r"best-performing one per row is highlighted in bold.}",
            r"  \label{tab:ap50_results}",
            r"  \centering",
            r"  \begin{tabular}{" + self._article_colspec(col_keys) + "}",
            r"    \toprule",
            "    Dataset & " + " & ".join(headers) + r" \\",
            r"    \midrule",
        ]

        def row_line(label, row_stats):
            best_key, best_val = None, float("-inf")
            for k in self.BOLD_GROUP:
                v = row_stats.get(k)
                if v is not None and v[0] > best_val:
                    best_val, best_key = v[0], k

            cells = [self._fmt_cell(row_stats.get(k), bold=(k == best_key)) for k in col_keys]
            return f"    {label} & " + " & ".join(cells) + r" \\"

        for dataset, task in self.DATASET_ORDER:
            lines.append(row_line(f"{dataset} ({task})", stats[dataset]))

        avg_stats = self._compute_average_row(stats, col_keys)
        rank_stats = self._compute_rank_row(stats, col_keys)

        def rank_row_line(label, row_stats):
            best_key, best_val = None, float("inf")
            for k in self.BOLD_GROUP:
                v = row_stats.get(k)
                if v is not None and v[0] < best_val:
                    best_val, best_key = v[0], k

            cells = [self._fmt_rank_cell(row_stats.get(k), bold=(k == best_key)) for k in col_keys]
            return f"    {label} & " + " & ".join(cells) + r" \\"

        lines.append(r"    \midrule")
        lines.append(row_line("Average (OD)", avg_stats))
        lines.append(rank_row_line("Avg Rank (OD)", rank_stats))
        lines.append(r"    \bottomrule")
        lines.append(r"  \end{tabular}")
        lines.append(r"\end{table*}")

        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"Article LaTeX table saved to {output_file}")

    def generate_article_table_csv(self, csv_path, output_file="ap50_article_table.csv"):
        """Same data as generate_article_table, as a CSV with separate mean/std columns per method."""
        stats = self.build_article_stats(csv_path)
        col_keys = [c[0] for c in self.ARTICLE_COLUMNS]
        avg_stats = self._compute_average_row(stats, col_keys)

        records = []
        for dataset, task in self.DATASET_ORDER:
            row = {"dataset": dataset, "task": task}
            for col_key in col_keys:
                val = stats[dataset][col_key]
                row[f"{col_key}_mean"] = round(val[0], 1) if val is not None else np.nan
                row[f"{col_key}_std"] = round(val[1], 1) if val is not None else np.nan
            records.append(row)

        avg_row = {"dataset": "Average", "task": "OD"}
        for col_key in col_keys:
            val = avg_stats[col_key]
            avg_row[f"{col_key}_mean"] = round(val[0], 1) if val is not None else np.nan
            avg_row[f"{col_key}_std"] = round(val[1], 1) if val is not None else np.nan
        records.append(avg_row)

        pd.DataFrame(records).to_csv(output_file, index=False)
        print(f"Article CSV table saved to {output_file}")

    def create_summary_plot_per_dataset(self, df: pd.DataFrame):
        print(f"method names: {df['method'].unique()}")
        df_upper_baseline = df[df["method"].isin(["standard_yolo"])]
        df_sam = df[(df["method"] == "sam") & (df["n_labels"] == 80)]

        results = dict()
        for dataset_name in sorted(df_upper_baseline["dataset"].unique(), reverse=True):
            df_sam_filtered = df_sam[df_sam["dataset"] == dataset_name]
            df_upper_baseline_filtered = df_upper_baseline[df_upper_baseline["dataset"] == dataset_name]
            mean_ap50_sam = np.mean(df_sam_filtered["AP50"].values * 100)
            std_ap50_sam = np.std(df_sam_filtered["AP50"].values * 100)
            mean_ap50_upper_baseline = np.mean(df_upper_baseline_filtered["AP50"].values * 100)
            std_ap50_upper_baseline = np.std(df_upper_baseline_filtered["AP50"].values * 100)
            results[dataset_name] = (mean_ap50_sam, std_ap50_sam, mean_ap50_upper_baseline, std_ap50_upper_baseline)

        dataset_names = list(results.keys())
        sam_means = [results[d][0] for d in dataset_names]
        sam_stds = [results[d][1] for d in dataset_names]
        baseline_means = [results[d][2] for d in dataset_names]

        y = np.arange(len(dataset_names))
        height = 0.35

        fig, ax = plt.subplots(figsize=(8, 8))

        ax.barh(y - height / 2, sam_means, height, xerr=sam_stds, label="SAM_AL_160", capsize=4, zorder=3)
        ax.barh(y + height / 2, baseline_means, height, label="baseline_upper", color="firebrick", zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels(dataset_names, fontsize=12)
        ax.set_xticks([np.round(i * 10, 0) for i in range(11)])
        ax.set_xticklabels([str(np.round(i * 10, 0)) for i in range(11)], fontsize=12)
        ax.set_xlabel("AP50", fontsize=12)
        ax.set_title("AP50 per dataset", fontsize=12)
        ax.legend(loc="center", bbox_to_anchor=(0.87, 0.6), fontsize=12)
        plt.xlim(0, 100)
        plt.grid(zorder=0)
        plt.tight_layout()
        plt.savefig("ap50_per_dataset_summary.png", dpi=300)


if __name__ == "__main__":
    ROOT_DIR = "runs/"
    OUTPUT_CSV = "results_summary.csv"
    OUTPUT_LATEX = "ap50_table.txt"
    AVERAGE_OVER_DATASETS = False

    summarizer = ExperimentSummarizer(ROOT_DIR)

    df = summarizer._collect()
    df = df[~df["method"].isin(["weak_yolo"])]
    summarizer.create_summary_plot_per_dataset(df)

    group_cols = ["dataset", "method", "n_labels"]
    df_agg = summarizer._aggregate(df=df, group_cols=group_cols)
    df_agg = summarizer.add_average_rows_per_method(df_agg)
    print(df_agg)

    if OUTPUT_CSV:
        df_agg.to_csv(OUTPUT_CSV, index=False)

    summarizer.plot_average_ap50(df_agg, output_file="average_ap50_plot.png")
    summarizer.generate_latex_table(df_agg, output_file=OUTPUT_LATEX)

    summarizer.generate_article_table(
        csv_path="results_summary_per_run-PPL-KD_UT.csv",
        output_file="ap50_article_table.txt",
    )
    summarizer.generate_article_table_csv(
        csv_path="results_summary_per_run-PPL-KD_UT.csv",
        output_file="ap50_article_table.csv",
    )

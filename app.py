from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
import yaml
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from torch_geometric.loader import LinkNeighborLoader

from models.graphids import GraphIDS
from utils.dataloaders import NetFlowDataset
from utils.trainers import test as evaluate_test

st.set_page_config(
    page_title="NetGraph-IDS — Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
)


def load_yaml_config(config_path: str) -> dict:
    with open(config_path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return {
        key: val["value"] if isinstance(val, dict) and "value" in val else val
        for key, val in raw.items()
    }


@st.cache_data(show_spinner="Running GraphIDS inference on test graph...")
def run_test_inference(
    config_path: str,
    checkpoint_path: str,
    data_dir: str,
    split_mode: str,
    seed: int,
) -> dict:
    cfg = load_yaml_config(config_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = NetFlowDataset(
        name=cfg["dataset"],
        data_dir=data_dir,
        force_reload=False,
        fraction=cfg.get("fraction"),
        data_type=cfg["data_type"],
        seed=seed,
        split_mode=split_mode,
    )

    model = GraphIDS(
        ndim_in=dataset.num_node_features,
        edim_in=dataset.num_edge_features,
        edim_out=cfg["edim_out"],
        embed_dim=cfg["ae_embedding_dim"],
        num_heads=4,
        num_layers=cfg["num_layers"],
        window_size=cfg["window_size"],
        dropout=cfg["dropout"],
        ae_dropout=cfg["ae_dropout"],
        positional_encoding=cfg["positional_encoding"],
        agg_type=cfg["agg_type"],
        mask_ratio=cfg["mask_ratio"],
    ).to(device)

    _, saved_threshold = model.load_checkpoint(checkpoint_path)

    fanout = cfg["fanout"]
    fanout_list = [fanout] if fanout != -1 else [-1]
    shuffle = cfg["positional_encoding"] == "None"

    test_loader = LinkNeighborLoader(
        data=dataset.test_graph,
        num_neighbors=fanout_list,
        edge_label_index=dataset.test_graph.edge_index,
        edge_label=dataset.test_graph.edge_labels,
        batch_size=cfg["batch_size"],
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
    )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    _, pr_auc, errors, labels, pred_time = evaluate_test(
        model,
        test_loader,
        cfg["ae_batch_size"],
        cfg["window_size"],
        device,
        threshold=saved_threshold,
    )

    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
    )

    edge_index = dataset.test_graph.edge_index.cpu().numpy()
    return {
        "errors": errors.cpu().numpy(),
        "labels": labels.cpu().numpy(),
        "src_nodes": edge_index[0],
        "dst_nodes": edge_index[1],
        "saved_threshold": float(saved_threshold)
        if saved_threshold is not None
        else float(errors.mean()),
        "pr_auc": float(pr_auc),
        "pred_time": float(pred_time),
        "peak_vram_mb": float(peak_vram_mb),
        "num_nodes": int(dataset.num_nodes),
        "num_features": int(dataset.num_edge_features),
        "device": device,
    }


def compute_metrics_at_threshold(
    errors: np.ndarray, labels: np.ndarray, threshold: float
) -> dict:
    preds = (errors > threshold).astype(int)
    return {
        "preds": preds,
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "flagged": int(preds.sum()),
        "cm": confusion_matrix(labels, preds, labels=[0, 1]),
    }


def plot_error_distribution(
    errors: np.ndarray, labels: np.ndarray, threshold: float
) -> go.Figure:
    sample_idx = np.arange(len(errors))
    if len(errors) > 50_000:
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(errors), size=50_000, replace=False)

    df_plot = pd.DataFrame(
        {
            "Reconstruction Error": np.clip(errors[sample_idx], 1e-8, None),
            "Class": np.where(labels[sample_idx] == 1, "Attack", "Benign"),
        }
    )
    fig = px.histogram(
        df_plot,
        x="Reconstruction Error",
        color="Class",
        barmode="overlay",
        nbins=80,
        log_y=True,
        color_discrete_map={"Benign": "#3b82f6", "Attack": "#ef4444"},
        opacity=0.65,
        title="Reconstruction Error Distribution (Test Set)",
    )
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text=f"Threshold ({threshold:.5f})",
        annotation_position="top right",
    )
    fig.update_layout(height=360, margin={"l": 20, "r": 20, "t": 45, "b": 20})
    return fig


def plot_pr_curve(
    errors: np.ndarray, labels: np.ndarray, precision_pt: float, recall_pt: float
) -> go.Figure:
    precision, recall, _ = precision_recall_curve(labels, errors)
    ap = average_precision_score(labels, errors)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            name=f"PR Curve (AP={ap:.4f})",
            line={"color": "#10b981", "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[recall_pt],
            y=[precision_pt],
            mode="markers",
            name="Current Threshold",
            marker={"color": "#f59e0b", "size": 11, "symbol": "diamond"},
        )
    )
    fig.update_layout(
        title="Precision-Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis={"range": [0, 1.02]},
        yaxis={"range": [0, 1.02]},
        height=360,
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
    )
    return fig


def plot_confusion_matrix(cm: np.ndarray) -> go.Figure:
    fig = px.imshow(
        cm,
        text_auto=True,
        x=["Pred Benign", "Pred Attack"],
        y=["True Benign", "True Attack"],
        color_continuous_scale="Blues",
        title="Confusion Matrix",
    )
    fig.update_layout(height=360, margin={"l": 20, "r": 20, "t": 45, "b": 20})
    return fig


def plot_local_neighborhood(
    flow_idx: int,
    src_nodes: np.ndarray,
    dst_nodes: np.ndarray,
    errors: np.ndarray,
    labels: np.ndarray,
    threshold: float,
    max_neighbors: int = 40,
) -> go.Figure:
    target_src = int(src_nodes[flow_idx])
    target_dst = int(dst_nodes[flow_idx])

    mask = (
        (src_nodes == target_src)
        | (dst_nodes == target_src)
        | (src_nodes == target_dst)
        | (dst_nodes == target_dst)
    )
    neighbor_indices = np.where(mask)[0]
    if len(neighbor_indices) > max_neighbors:
        # Keep the target flow and highest-error neighbors
        sorted_nbrs = neighbor_indices[np.argsort(-errors[neighbor_indices])]
        neighbor_indices = np.unique(
            np.concatenate(([flow_idx], sorted_nbrs[: max_neighbors - 1]))
        )

    graph = nx.Graph()
    for idx in neighbor_indices:
        u = f"Host {int(src_nodes[idx])}"
        v = f"Host {int(dst_nodes[idx])}"
        graph.add_edge(u, v)

    pos = nx.spring_layout(graph, seed=42)

    edge_traces = []
    for idx in neighbor_indices:
        u = f"Host {int(src_nodes[idx])}"
        v = f"Host {int(dst_nodes[idx])}"
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        is_target = idx == flow_idx
        is_flagged = errors[idx] > threshold
        color = "#ef4444" if is_target else ("#f59e0b" if is_flagged else "#64748b")
        width = 3.5 if is_target else (1.8 if is_flagged else 0.9)
        edge_traces.append(
            go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode="lines",
                line={"width": width, "color": color},
                hoverinfo="text",
                text=(
                    f"Flow #{idx} | err={errors[idx]:.5f} | "
                    f"true={'Attack' if labels[idx] == 1 else 'Benign'}"
                ),
                showlegend=False,
            )
        )

    node_x = [pos[node][0] for node in graph.nodes()]
    node_y = [pos[node][1] for node in graph.nodes()]
    node_colors = [
        "#ef4444" if node in {f"Host {target_src}", f"Host {target_dst}"} else "#3b82f6"
        for node in graph.nodes()
    ]
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=list(graph.nodes()),
        textposition="top center",
        marker={"size": 12, "color": node_colors, "line": {"width": 1, "color": "#ffffff"}},
        showlegend=False,
    )

    fig = go.Figure(data=[*edge_traces, node_trace])
    fig.update_layout(
        title=(
            f"1-Hop IP Neighborhood for Flow #{flow_idx} "
            f"(Host {target_src} → Host {target_dst})"
        ),
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        height=420,
        margin={"l": 10, "r": 10, "t": 45, "b": 10},
    )
    return fig


def main() -> None:
    st.title("🛡️ NetGraph-IDS — Network Intrusion Detection Dashboard")
    st.caption(
        "Interactive evaluation, threshold tuning, and local graph neighborhood "
        "inspection for E-GraphSAGE + Transformer Autoencoder."
    )

    config_files = sorted(str(p) for p in Path("configs").glob("*.yaml"))
    ckpt_files = sorted(str(p) for p in Path("checkpoints").glob("*.ckpt"))

    with st.sidebar:
        st.header("Configuration")
        default_cfg_idx = next(
            (i for i, p in enumerate(config_files) if "NF-UNSW-NB15-v3" in p), 0
        )
        config_path = st.selectbox("Config YAML", config_files, index=default_cfg_idx)

        if not ckpt_files:
            st.error("No checkpoints found in checkpoints/. Train a model first.")
            st.stop()

        checkpoint_path = st.selectbox("Checkpoint", ckpt_files, index=0)
        data_dir = st.text_input("Data Directory", value="data/")
        split_mode = st.selectbox(
            "Split Mode", ["stratified", "temporal", "temporal_shift_aware"], index=0
        )
        seed = st.number_input("Seed", min_value=0, max_value=10000, value=24, step=1)
        gpu_label = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        )
        st.info(f"Compute device: **{gpu_label}**")

    results = run_test_inference(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        data_dir=data_dir,
        split_mode=split_mode,
        seed=int(seed),
    )

    errors = results["errors"]
    labels = results["labels"]
    saved_th = results["saved_threshold"]

    min_err = float(np.min(errors))
    max_err = float(np.percentile(errors, 99.5))
    max_err = max(max_err, saved_th * 2.0, min_err + 1e-4)

    col_slider, col_reset = st.columns([5, 1])
    with col_reset:
        st.write("")
        if st.button("Reset Threshold"):
            st.session_state["threshold_slider"] = saved_th
    with col_slider:
        threshold = st.slider(
            "Anomaly Threshold (Reconstruction Error)",
            min_value=min_err,
            max_value=max_err,
            value=st.session_state.get("threshold_slider", min(saved_th, max_err)),
            format="%.5f",
            key="threshold_slider",
        )

    metrics = compute_metrics_at_threshold(errors, labels, threshold)

    kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)
    kpi1.metric("Macro F1", f"{metrics['macro_f1']:.4f}")
    kpi2.metric("PR-AUC", f"{results['pr_auc']:.4f}")
    kpi3.metric("Precision", f"{metrics['precision']:.4f}")
    kpi4.metric("Recall", f"{metrics['recall']:.4f}")
    kpi5.metric("Flagged Flows", f"{metrics['flagged']:,} / {len(labels):,}")
    kpi6.metric(
        "Inference / VRAM",
        f"{results['pred_time']:.2f}s",
        f"{results['peak_vram_mb']:.0f} MB",
    )

    st.plotly_chart(
        plot_error_distribution(errors, labels, threshold), use_container_width=True
    )

    col_pr, col_cm = st.columns(2)
    with col_pr:
        st.plotly_chart(
            plot_pr_curve(errors, labels, metrics["precision"], metrics["recall"]),
            use_container_width=True,
        )
    with col_cm:
        st.plotly_chart(
            plot_confusion_matrix(metrics["cm"]), use_container_width=True
        )

    st.subheader("Flagged & Anomalous Flows Explorer")
    filter_mode = st.radio(
        "Filter flows",
        ["All Flagged (Pred=1)", "True Positives", "False Positives", "False Negatives"],
        horizontal=True,
    )

    preds = metrics["preds"]
    if filter_mode == "All Flagged (Pred=1)":
        mask = preds == 1
    elif filter_mode == "True Positives":
        mask = (preds == 1) & (labels == 1)
    elif filter_mode == "False Positives":
        mask = (preds == 1) & (labels == 0)
    else:
        mask = (preds == 0) & (labels == 1)

    matching_idx = np.where(mask)[0]
    sorted_idx = matching_idx[np.argsort(-errors[matching_idx])][:200]

    df_flows = pd.DataFrame(
        {
            "Flow Index": sorted_idx,
            "Source Node": results["src_nodes"][sorted_idx],
            "Dest Node": results["dst_nodes"][sorted_idx],
            "Reconstruction Error": np.round(errors[sorted_idx], 6),
            "Predicted": preds[sorted_idx],
            "True Label": labels[sorted_idx],
        }
    )

    col_tbl, col_graph = st.columns([1, 1.2])
    with col_tbl:
        st.dataframe(df_flows, use_container_width=True, height=420)

    with col_graph:
        if len(sorted_idx) > 0:
            selected_flow = st.selectbox(
                "Inspect 1-Hop Neighborhood of Flow Index",
                options=sorted_idx.tolist(),
                index=0,
            )
            st.plotly_chart(
                plot_local_neighborhood(
                    int(selected_flow),
                    results["src_nodes"],
                    results["dst_nodes"],
                    errors,
                    labels,
                    threshold,
                ),
                use_container_width=True,
            )
        else:
            st.info("No flows match the selected filter at this threshold.")


if __name__ == "__main__":
    main()

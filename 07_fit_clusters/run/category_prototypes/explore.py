"""Render the held-out article explorer from the learned 64-dimensional space."""
from neighbors import neighborhood
from prototype_model import FittedPrototypes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.decomposition import PCA
from bokeh.models import ColumnDataSource, HoverTool
from bokeh.palettes import Category10
from bokeh.plotting import figure, output_file, save
from bokeh.resources import INLINE
from cues import combine, encode_cues
from fit import HERE, PrototypeModel, load_data

def main():
    torch.set_num_threads(4)
    data, features = load_data()
    state = torch.load(HERE / "model.pt", weights_only=True)
    cues = encode_cues(data.summary,state["cues"]) if "cues" in state else None
    x = combine(features,state["mode"],cues)
    if "memory" in state:
        x = torch.cat([x,.65*neighborhood(features[1],state["memory"])],1)
    model = FittedPrototypes(state)
    model.eval()
    with torch.no_grad():
        vectors = torch.cat([F.normalize(model.project(v)) for v in x.split(1024)]).numpy()
    assignments = pd.read_csv(HERE / "article_assignments.csv").set_index("article_id").loc[data.article_id]
    with torch.no_grad():
        replay = torch.cat([model(batch).argmax(1) for batch in x.split(1024)]).numpy()
    np.testing.assert_array_equal(replay, assignments.final_cluster_id.to_numpy())
    pca = PCA(n_components=2,random_state=42).fit(vectors[data.split.eq("train")])
    pts = pca.transform(vectors)
    frame = data.merge(assignments[["final_cluster_id","proposed_category","confidence"]],on="article_id",validate="one_to_one")
    frame["x"],frame["y"] = pts.T
    chart = figure(title="Category prototypes | all article summaries",sizing_mode="stretch_width",height=640,
                   tools="pan,wheel_zoom,box_zoom,reset,save",active_scroll="wheel_zoom",
                   x_axis_label=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
                   y_axis_label=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    for c,name in enumerate(state["names"]):
        group = frame.loc[frame.final_cluster_id.eq(c), ["x","y","summary","final_cluster_id","proposed_category","ai_reference_category","split","confidence"]].reset_index(drop=True)
        chart.scatter("x","y",source=ColumnDataSource(group),size=5,alpha=.53,color=Category10[10][c],legend_label=f"{c}  {name}")
    chart.add_tools(HoverTool(tooltips="""<div style="width:380px;white-space:normal"><b>Cluster @final_cluster_id &middot; @proposed_category</b><br>AI category @ai_reference_category<br>Partition @split<br>Score @confidence{0.000}<p>@summary</p></div>"""))
    chart.legend.click_policy="hide"
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    for c, name in enumerate(state["names"]):
        points = frame.loc[frame.final_cluster_id.eq(c)]
        ax.scatter(points.x, points.y, s=3, alpha=.45, color=Category10[10][c], label=f"{c}  {name}")
    ax.set(title=f"Summary embeddings by final category | {len(frame):,} articles",
           xlabel=chart.xaxis.axis_label, ylabel=chart.yaxis.axis_label)
    ax.legend(loc="center left", bbox_to_anchor=(1,.5), markerscale=3, frameon=False)
    fig.savefig(HERE / "cluster_map.png", dpi=125)
    plt.close(fig)
    output_file(HERE / "article_explorer.html", title="Category prototype review")
    save(chart,resources=INLINE)

if __name__ == "__main__":
    main()

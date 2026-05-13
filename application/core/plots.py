import json
from collections import defaultdict

import cv2
import matplotlib.pyplot as plt
import networkx as nx


def generate_trajectory_plot(clean_json_path, output_path):
    with open(clean_json_path, "r") as f:
        data = json.load(f)

    if not data:
        return

    xs = [point["x"] for point in data]
    ys = [point["y"] for point in data]

    plt.figure(figsize=(6, 6))

    plt.plot(xs, ys, marker="o")

    plt.scatter(xs[0], ys[0])
    plt.text(xs[0], ys[0], "START")

    plt.scatter(xs[-1], ys[-1])
    plt.text(xs[-1], ys[-1], "END")

    plt.gca().invert_yaxis()
    plt.title("Finger Movement Trajectory")
    plt.xlabel("X")
    plt.ylabel("Y")

    plt.savefig(output_path)
    plt.close()


def generate_direction_plot(clean_json_path, output_path):
    with open(clean_json_path, "r") as f:
        data = json.load(f)

    if len(data) < 2:
        return

    xs = [point["x"] for point in data]
    ys = [point["y"] for point in data]

    plt.figure(figsize=(6, 6))

    plt.quiver(
        xs[:-1],
        ys[:-1],
        [xs[i + 1] - xs[i] for i in range(len(xs) - 1)],
        [ys[i + 1] - ys[i] for i in range(len(ys) - 1)],
        angles="xy",
        scale_units="xy",
        scale=1
    )

    plt.gca().invert_yaxis()
    plt.title("Finger Movement Direction")
    plt.xlabel("X")
    plt.ylabel("Y")

    plt.savefig(output_path)
    plt.close()


def generate_heatmap_plot(clean_json_path, output_path):
    with open(clean_json_path, "r") as f:
        data = json.load(f)

    if len(data) < 2:
        return

    xs = [point["x"] for point in data]
    ys = [point["y"] for point in data]

    plt.figure(figsize=(6, 6))

    plt.hist2d(xs, ys, bins=30)
    plt.gca().invert_yaxis()
    plt.title("Finger Exploration Heatmap")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.colorbar()

    plt.savefig(output_path)
    plt.close()


def generate_transition_graph(analysis_json_path, output_path):
    with open(analysis_json_path, "r") as f:
        data = json.load(f)

    transitions = data["transitions"]

    if not transitions:
        return

    G = nx.DiGraph()

    for transition in transitions:
        src, dst = transition.split("->")

        if G.has_edge(src, dst):
            G[src][dst]["weight"] += 1
        else:
            G.add_edge(src, dst, weight=1)

    plt.figure(figsize=(6, 6))

    pos = nx.spring_layout(G)
    edge_labels = nx.get_edge_attributes(G, "weight")

    nx.draw(G, pos, with_labels=True)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)

    plt.title("Transition Graph")

    plt.savefig(output_path)
    plt.close()


def generate_spatial_transition_graph(
    analysis_json_path,
    region_json_path,
    output_path,
    background_image_path=None
):
    with open(analysis_json_path, "r") as f:
        data = json.load(f)

    with open(region_json_path, "r") as f:
        regions = json.load(f)

    sequence = data["sequence"]

    if len(sequence) < 2:
        return

    centers = {}

    for name, (x1, y1, x2, y2) in regions.items():
        centers[name] = (
            (x1 + x2) / 2,
            (y1 + y2) / 2
        )

    transition_count = defaultdict(int)

    for i in range(len(sequence) - 1):
        key = (sequence[i], sequence[i + 1])
        transition_count[key] += 1

    plt.figure(figsize=(8, 8))

    if background_image_path:
        img = cv2.imread(background_image_path)

        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            plt.imshow(img, extent=[0, 1, 1, 0])

    for name, (x1, y1, x2, y2) in regions.items():
        rect = plt.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            fill=False,
            linewidth=2
        )

        plt.gca().add_patch(rect)

        cx, cy = centers[name]
        plt.text(cx, cy, name, ha="center", va="center")

    for (src, dst), count in transition_count.items():
        x1, y1 = centers[src]
        x2, y2 = centers[dst]

        dx = x2 - x1
        dy = y2 - y1

        plt.arrow(
            x1,
            y1,
            dx,
            dy,
            length_includes_head=True,
            head_width=0.015,
            linewidth=1 + count,
            alpha=0.8
        )

    plt.xlim(0, 1)
    plt.ylim(1, 0)
    plt.title("Spatial Transition Graph")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid()

    plt.savefig(output_path)
    plt.close()
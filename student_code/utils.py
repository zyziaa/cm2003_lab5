import matplotlib.pyplot as plt


def plot_images(dataset, title, channel=0):
    # Plot 10 images starting from start_index
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.suptitle(title)

    batch = next(iter(dataset))
    imgs=batch["image"]
    labels=batch["label"]

    for i, ax in enumerate(axes.flat):
        img=imgs[i, channel].cpu().numpy()
        label=labels[i, 0].cpu().numpy()

        ax.imshow(img, cmap='gray')
        ax.imshow(label, cmap='Reds', alpha=0.5)  #overlay the label with some transparency
        ax.set_title(f"Slice {i}")
        ax.axis('off')

    plt.tight_layout()
    plt.show()

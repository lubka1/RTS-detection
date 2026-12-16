import config
import argparse
import utils
import data_utils
import tensorflow.keras as keras
import numpy as np
import matplotlib.pyplot as plt


def main(fusion_type, model_path, channels="all", n=None, strategy=None, attention=None, backbone=None):
    """Loads a trained model and predicts on n random chips of the test regions."""

    # Load test dataset (same channels as in training)
    test_dataset, _ = data_utils.get_test_data(fusion_type, channels)
    sizes = test_dataset.input_sizes
    if fusion_type == "early":
        N, M = sizes[0], None
    else:
        M, N = sizes

    # Load the model with the trained weights
    model = utils.load_model(fusion_type, N, M, model_path=model_path, transfer_learning=False,
                             strategy=strategy, attention=attention, backbone=backbone)

    # If no specific number of images is given, predict on all available images
    if n is None:
        n = len(test_dataset)
    ids = np.random.choice(np.arange(len(test_dataset)), size=n, replace=False)

    # Background image: true colour if B04 B03 B02 are among the channels, otherwise the first channel
    rgb = [test_dataset.channels.index(b) for b in ("B04", "B03", "B02") if b in test_dataset.channels]

    fig, axes = plt.subplots(n, 3, figsize=(15, 5 * n))
    axes = np.asarray(axes).reshape(n, 3)

    for i, ax_row in zip(ids, axes):
        x, gt_mask = test_dataset[i]
        inputs = x[None] if fusion_type == "early" else [a[None] for a in x]
        pr_mask = model.predict(inputs, verbose=0).round()[0, ..., 0]

        full, _ = test_dataset.read(i)           # all chosen channels, for the background image
        image = data_utils.denormalize(full[..., rgb] if len(rgb) == 3 else full[..., 0])

        ax_row[0].imshow(image, cmap=None if len(rgb) == 3 else 'gray')
        ax_row[0].set_title(f'{test_dataset.ids[i]} ({"B04 B03 B02" if len(rgb) == 3 else test_dataset.channels[0]})')
        ax_row[0].axis('off')

        ax_row[1].imshow(gt_mask[..., 0], cmap='gray')
        ax_row[1].set_title('Ground Truth')
        ax_row[1].axis('off')

        ax_row[2].imshow(pr_mask, cmap='gray')
        ax_row[2].set_title('Predicted Mask')
        ax_row[2].axis('off')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fusion", type=str, required=True, choices=["early", "middle", "late"], help="Fusion type used for training")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained model weights")
    parser.add_argument("--channels", nargs="+", default=["all"], help="the channels used in training (preset or names)")
    parser.add_argument("--n", type=int, help="Number of random images to predict on", default=None)
    parser.add_argument("--data", default=config.DATA_DIR, help="folder with the repaired patches (data_fixed)")
    parser.add_argument("--strategy", choices=["concat", "average", "gated"], default=config.STRATEGY,
                        help="middle / late fusion: the strategy used in training")
    parser.add_argument("--attention", type=int, choices=[0, 1], default=int(config.ATTENTION),
                        help="middle / late fusion: 1 if the model was trained with attention")
    parser.add_argument("--backbone", choices=["resnet50", "resnet34", "resnet18"], default=config.BACKBONE,
                        help="the --backbone used in training")

    args = parser.parse_args()
    config.DATA_DIR = args.data
    main(args.fusion, args.model_path, args.channels, n=args.n, strategy=args.strategy, attention=bool(args.attention),
         backbone=args.backbone)


import config

import os
import argparse
import utils
import data_utils
import tensorflow.keras as keras


def main(fusion_type, model_path, channels="all", strategy=None, attention=None, backbone=None):
    """Loads a trained model and evaluates it on the test regions (see data_utils.py)."""

    # Load test dataset (same channels as in training)
    test_dataset, test_dataloader = data_utils.get_test_data(fusion_type, channels)
    sizes = test_dataset.input_sizes
    if fusion_type == "early":
        N, M = sizes[0], None
    else:
        M, N = sizes
    print(f"[INFO] test chips: {len(test_dataset)} | channels: {' '.join(test_dataset.channels)}")

    # Load the model with weights (no ImageNet download needed, the weights are overwritten)
    model = utils.load_model(fusion_type, N, M, model_path=model_path, transfer_learning=False,
                             strategy=strategy, attention=attention, backbone=backbone)

    # make sure its the same from training
    model.compile(optimizer=config.optim,  #
              loss=config.total_loss,
              metrics=[keras.metrics.BinaryIoU(target_class_ids=[1], threshold=0.5)])

    # Evaluate the model
    scores = model.evaluate(test_dataloader)

    print(f"Evaluating model: {model_path}")
    print("Loss: {:.5}".format(scores[0]))
    print("Mean IOU: {:.5}".format(scores[1]))  # IOU is the first metric after loss


    return scores[1]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fusion", type=str, required=True, choices=["early", "middle","late"], help="Fusion type used for training")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained model weights")
    parser.add_argument("--channels", nargs="+", default=["all"], help="the channels used in training (preset or names)")
    parser.add_argument("--data", default=config.DATA_DIR, help="folder with the repaired patches (data_fixed)")
    parser.add_argument("--strategy", choices=["concat", "average", "gated"], default=config.STRATEGY,
                        help="middle / late fusion: the strategy used in training")
    parser.add_argument("--attention", type=int, choices=[0, 1], default=int(config.ATTENTION),
                        help="middle / late fusion: 1 if the model was trained with attention")
    parser.add_argument("--backbone", choices=["resnet50", "resnet34", "resnet18"], default=config.BACKBONE,
                        help="the --backbone used in training")

    args = parser.parse_args()
    config.DATA_DIR = args.data
    main(args.fusion, args.model_path, args.channels, strategy=args.strategy, attention=bool(args.attention),
         backbone=args.backbone)

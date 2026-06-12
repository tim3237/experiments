"""
Implementation of a toy example: We sample random sequences of a randomly initialised, fixed vocabulary.
We train an encoder and decoder for binary position relations using a mask infilling task on relation labels.
For training, we use a sequence length of 128 and evaluate on sequences of length up to 1024.

This experiment is motivated by five questions:
    1. Can we effectively encode token position relations for fixed host embeddings?
    2. Full relative position labels are highly redundant. Can we recover masked relation labels?
    3. Is the encoding sequence length-extrapolatable?
    4. How many emphasis repetitions does it take for effective encoding?
    5. How effective are different emphasis styles in comparison?
"""

import json
from time import time

import torch
from json import dump
from pathlib import Path

from relcode.relation_encoding import RelationEncoder, position_to_relation_labels
from relcode.relation_decoding import RelationPredictor

try:
    import numpy as np
    numpy_ready = True
except ModuleNotFoundError as _:
    numpy_ready = False
    print("Failed to import numpy. No plots will be generated, statistics will be saved as json only.")
try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.gridspec import GridSpec
    matplotlib_ready = True
except ModuleNotFoundError as _:
    matplotlib_ready = False
    print("Failed to import from matplotlib. No plots will be generated, statistics will be saved as json only.")


if __name__ == "__main__":
    ENCODING_SETUPS = [
        ({"num_iter": (0, 1), "mix": ("full", "full")}, "[0,1]"),  # attention-based mixing only
        ({"num_iter": (0, 2), "mix": ("full", "full")}, "[0,2]"),
        ({"num_iter": (0, 3), "mix": ("full", "full")}, "[0,3]"),
        ({"num_iter": (0, 1), "mix": ("positive", "positive")}, "[0,1]+"),
        ({"num_iter": (0, 2), "mix": ("positive", "positive")}, "[0,2]+"),
        ({"num_iter": (0, 3), "mix": ("positive", "positive")}, "[0,3]+"),
        ({"num_iter": (1, 0), "mix": ("full", "full")}, "[1,0]"),  # value-based mixing only
        ({"num_iter": (2, 0), "mix": ("full", "full")}, "[2,0]"),
        ({"num_iter": (3, 0), "mix": ("full", "full")}, "[3,0]"),
        ({"num_iter": (1, 0), "mix": ("positive", "positive")}, "[1,0]+"),
        ({"num_iter": (2, 0), "mix": ("positive", "positive")}, "[2,0]+"),
        ({"num_iter": (3, 0), "mix": ("positive", "positive")}, "[3,0]+"),
        ({"num_iter": (2, 1), "mix": ("full", "full")}, "[2,1]")]  # value mixing with a final attention mixing pass
    EMBEDDING_DIM = 256
    NUM_EMBEDDINGS = 1 << 14

    MASK_STYLE = "attention"  # "label" for MASK labels or "attention" for masking respective attention completely
    USE_CLASS_WEIGHTS = True
    NUM_RELATIONS = 8  # far_left, -3, -2, -1, 1, 2, 3, far_right

    TRAIN_BATCH_SIZE = 1024
    TRAIN_SEQUENCE_LENGTH = 128
    TRAIN_STEPS = 5000
    START_LEARNING_RATE = 1e-3
    START_STEPS = TRAIN_STEPS//5

    EVAL_BATCH_SIZE = 32
    MAX_EVAL_LENGTH = 1024

    PLOT_DATA_NUM = min(100, TRAIN_STEPS, MAX_EVAL_LENGTH - TRAIN_SEQUENCE_LENGTH)
    SAMPLE_CROP_SIZE = 50
    STATS_OUTPUT_DIR = "test_output"
    STATS_OUTPUT_FILE = "test_stats.json"
    CONTINUE_TEST = True
    Path(STATS_OUTPUT_DIR).mkdir(exist_ok=True)

    # -- training preparations --
    torch.manual_seed(431)
    torch.cuda.manual_seed(431)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def lr_schedule(s):
        """ Learning rate schedule with linearly decreasing start and constant rate (INITIAL_LR/10) afterwards.
        """
        if s < START_STEPS:
            return 1 - s / START_STEPS * 1/10
        else:
            return 1/10

    # -- setup fixed vocabulary --
    token_embeddings = torch.nn.Embedding(NUM_EMBEDDINGS, EMBEDDING_DIM)
    token_embeddings.weight.requires_grad = False
    token_embeddings = token_embeddings.to(device)

    def prepare_batch(batch_size=TRAIN_BATCH_SIZE, sequence_length=TRAIN_SEQUENCE_LENGTH):
        """ Generates a new batch of random samples.
        """
        position_ids = torch.arange(sequence_length, dtype=torch.int64, device=device)
        targets = position_to_relation_labels(position_ids, False, 4)
        targets = targets.unsqueeze(0).expand(batch_size, *targets.shape)
        token_ids = torch.randint(NUM_EMBEDDINGS, (batch_size, sequence_length), device=device)
        token_embeds = token_embeddings(token_ids)
        label_dropout = torch.rand_like(targets, dtype=torch.float) < 0.5  # randomly drop 50% of labels from input
        if MASK_STYLE == "attention":
            mask = label_dropout.logical_not().int()  # 0/1-attention mask
            in_labels = torch.where(label_dropout, torch.zeros_like(targets), targets)
        else:
            mask = None
            in_labels = torch.where(label_dropout, torch.full_like(targets, NUM_RELATIONS), targets)
        return token_embeds, mask, in_labels, targets

    # -- Prepare sample data to show classification on the same input for better comparison. --
    # We use a sample of each full train and evaluation length and show a center crop assuming
    # both SAMPLE_CROP_SIZE < MAX_EVAL_LENGTH and SAMPLE_CROP_SIZE < TRAIN_SEQUENCE_LENGTH.
    eval_sample = prepare_batch(batch_size=1, sequence_length=MAX_EVAL_LENGTH)
    eval_crop_start = eval_sample[0].shape[1] // 2 - SAMPLE_CROP_SIZE // 2
    eval_crop_end = eval_crop_start + SAMPLE_CROP_SIZE
    train_sample = prepare_batch(batch_size=1, sequence_length=TRAIN_SEQUENCE_LENGTH)
    train_crop_start = train_sample[0].shape[1] // 2 - SAMPLE_CROP_SIZE // 2
    train_crop_end = train_crop_start + SAMPLE_CROP_SIZE

    # -- prepare result container --
    logging_steps = TRAIN_STEPS//PLOT_DATA_NUM
    if CONTINUE_TEST:
        try:
            with open(STATS_OUTPUT_DIR + "/" + STATS_OUTPUT_FILE, "r") as stats_file:
                stats = json.load(stats_file)
        except FileNotFoundError as _:
            stats = None
    else:
        stats = None
    if stats is None:
        stats = {
            "train-loss": {"step": [(i + 1) * logging_steps for i in range(PLOT_DATA_NUM)]},
            "train-top1-acc": {"step": [(i + 1) * logging_steps for i in range(PLOT_DATA_NUM)]},
            "train-top3-acc": {"step": [(i + 1) * logging_steps for i in range(PLOT_DATA_NUM)]},
            "eval-sequence-length": {"length": [
                TRAIN_SEQUENCE_LENGTH + i * (MAX_EVAL_LENGTH - TRAIN_SEQUENCE_LENGTH) // (PLOT_DATA_NUM - 1)
                for i in range(PLOT_DATA_NUM)
            ]},
            "eval-sample": {"data_name": ["input", "top-1", "d-top-1"]},
            "eval-crop": {"data_name": ["input", "top-1", "d-top-1"]},
            "train-sample": {"data_name": ["input", "top-1", "d-top-1"]},
            "train-crop": {"data_name": ["input", "top-1", "d-top-1"]}
        }

    for encoder_kwargs, setup_name in ENCODING_SETUPS:
        if setup_name in stats["eval-sequence-length"]:
            continue  # model is already evaluated

        input_relations = NUM_RELATIONS + 1 if MASK_STYLE == "label" else NUM_RELATIONS  # add mask embedding for input
        position_encoder = RelationEncoder(EMBEDDING_DIM, input_relations, residual_weight=0.1, **encoder_kwargs)
        position_predictor = RelationPredictor(EMBEDDING_DIM, NUM_RELATIONS,
                                               relation_weights="bi_positions" if USE_CLASS_WEIGHTS else None)
        position_encoder = position_encoder.to(device)
        position_predictor = position_predictor.to(device)

        # -- training --
        print(f"Training Setup {setup_name} ...")
        optimizer = torch.optim.Adam(
            list(position_encoder.parameters()) + list(position_predictor.parameters()), lr=START_LEARNING_RATE)
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_schedule)
        loss_sum = 0
        top1_score_sum = 0
        top3_score_sum = 0
        train_loss = []
        train_top1 = []
        train_top3 = []
        start_time = time()
        for step in range(TRAIN_STEPS):
            input_token_embeds, attention_mask, input_labels, target_labels = prepare_batch()
            encoded = position_encoder(input_token_embeds, input_labels, attention_mask=attention_mask)
            relation_scores = position_predictor(encoded)
            loss = position_predictor.compute_loss(relation_scores, target_labels)
            score_mask = torch.eye(target_labels.shape[1], device=relation_scores.device, dtype=torch.bool
                                   ).logical_not().unsqueeze(0).expand(target_labels.shape)
            top1_score_sum += (relation_scores.argmax(dim=-1) == target_labels)[score_mask].float().mean().item()
            top3_score_sum += (
                    relation_scores.topk(3, dim=-1)[1] == target_labels.unsqueeze(-1)
            ).any(dim=-1)[score_mask].float().mean().item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            lr_scheduler.step()

            loss_sum += loss.item()
            if (step+1) % logging_steps == 0:
                avg_loss = loss_sum/logging_steps
                avg_top1 = top1_score_sum/logging_steps
                avg_top3 = top3_score_sum/logging_steps
                train_loss.append(avg_loss)
                train_top1.append(avg_top1)
                train_top3.append(avg_top3)
                elapsed_time = time() - start_time
                avg_step_time = elapsed_time/(step+1)
                eta = avg_step_time * (TRAIN_STEPS - step - 1)
                print(f"Train step {step+1}/{TRAIN_STEPS}, loss={avg_loss}, top1-acc={avg_top1}, top3-acc={avg_top3}. "
                      + f"Progress: {int((step+1)/TRAIN_STEPS*100)}%, "
                      + f"ETA: {int(eta//3600):02d}:{int((eta % 3600)//60):02d}:{int(eta % 60):02d}")
                loss_sum = 0
                top1_score_sum = 0
                top3_score_sum = 0

        stats["train-loss"][setup_name] = train_loss
        stats["train-top1-acc"][setup_name] = train_top1
        stats["train-top3-acc"][setup_name] = train_top3

        # -- store input/output samples --
        print(f"Setting up sample input/output for Setup {setup_name} ...")
        with torch.no_grad():
            # -- sample with eval sequence length --
            input_token_embeds, attention_mask, input_labels, target_labels = (
                d.clone() if d is not None else None for d in eval_sample)
            encoded = position_encoder(input_token_embeds, input_labels, attention_mask=attention_mask)
            relation_scores = position_predictor(encoded)

            score_mask = torch.eye(target_labels.shape[1], device=relation_scores.device, dtype=torch.bool
                                   ).logical_not().unsqueeze(0).expand(target_labels.shape)
            acc1 = (relation_scores.argmax(dim=-1) == target_labels)[score_mask].float().mean().item()

            input_labels[attention_mask == 0] = -1
            input_labels = input_labels[0]
            target_labels = target_labels[0]
            target_labels[torch.eye(target_labels.shape[0], dtype=torch.bool)] = -1  # mask ignored labels
            relation_scores = relation_scores[0]
            top1_predictions = relation_scores.argmax(dim=-1)
            top1_predictions[torch.eye(target_labels.shape[0], dtype=torch.bool)] = -1  # mask ignored predictions
            # far_left/far_right labels outnumber precise position relations. d_top1 shows the top-1 precise relation
            d_top1_predictions = relation_scores[:, :, 1:-1].argmax(dim=-1) + 1
            d_top1_predictions[torch.eye(target_labels.shape[0], dtype=torch.bool)] = -1  # mask ignored predictions
            stats["eval-sample"][setup_name] = [
                input_labels.tolist(), top1_predictions.tolist(), d_top1_predictions.tolist()]
            stats["eval-crop"][setup_name] = [
                input_labels[eval_crop_start:eval_crop_end, eval_crop_start:eval_crop_end].tolist(),
                top1_predictions[eval_crop_start:eval_crop_end, eval_crop_start:eval_crop_end].tolist(),
                d_top1_predictions[eval_crop_start:eval_crop_end, eval_crop_start:eval_crop_end].tolist()]

            # -- sample with train sequence length --
            input_token_embeds, attention_mask, input_labels, target_labels = (
                d.clone() if d is not None else None for d in train_sample)
            encoded = position_encoder(input_token_embeds, input_labels, attention_mask=attention_mask)
            relation_scores = position_predictor(encoded)

            score_mask = torch.eye(target_labels.shape[1], device=relation_scores.device, dtype=torch.bool
                                   ).logical_not().unsqueeze(0).expand(target_labels.shape)
            acc1 = (relation_scores.argmax(dim=-1) == target_labels)[score_mask].float().mean().item()

            input_labels[attention_mask == 0] = -1
            input_labels = input_labels[0]
            target_labels = target_labels[0]
            target_labels[torch.eye(target_labels.shape[0], dtype=torch.bool)] = -1  # mask ignored labels
            relation_scores = relation_scores[0]
            top1_predictions = relation_scores.argmax(dim=-1)
            top1_predictions[torch.eye(target_labels.shape[0], dtype=torch.bool)] = -1  # mask ignored predictions
            # far_left/far_right labels outnumber precise position relations. d_top1 shows the top-1 precise relation
            d_top1_predictions = relation_scores[:, :, 1:-1].argmax(dim=-1) + 1
            d_top1_predictions[torch.eye(target_labels.shape[0], dtype=torch.bool)] = -1  # mask ignored predictions
            stats["train-sample"][setup_name] = [
                input_labels.tolist(), top1_predictions.tolist(), d_top1_predictions.tolist()]
            stats["train-crop"][setup_name] = [
                input_labels[train_crop_start:train_crop_end, train_crop_start:train_crop_end].tolist(),
                top1_predictions[train_crop_start:train_crop_end, train_crop_start:train_crop_end].tolist(),
                d_top1_predictions[train_crop_start:train_crop_end, train_crop_start:train_crop_end].tolist()]

        # -- evaluate on longer sequences --
        print(f"Evaluating Setup {setup_name} ...")
        sequence_length_performance = []
        with torch.no_grad():
            for length in stats["eval-sequence-length"]["length"]:
                input_token_embeds, attention_mask, input_labels, target_labels = prepare_batch(
                    batch_size=EVAL_BATCH_SIZE, sequence_length=length)

                encoded = position_encoder(input_token_embeds, input_labels, attention_mask=attention_mask)
                relation_scores = position_predictor(encoded)
                loss = position_predictor.compute_loss(relation_scores, target_labels)
                score_mask = torch.eye(target_labels.shape[1], device=relation_scores.device, dtype=torch.bool
                                       ).logical_not().unsqueeze(0).expand(target_labels.shape)
                sequence_length_performance.append(
                    (relation_scores.argmax(dim=-1) == target_labels)[score_mask].float().mean().item()
                )
            stats["eval-sequence-length"][setup_name] = sequence_length_performance

        with open(STATS_OUTPUT_DIR + "/" + STATS_OUTPUT_FILE, "w") as outfile:
            dump(stats, outfile)

    # -- plot/store stats --
    if matplotlib_ready and numpy_ready:
        # -- training loss --
        plt.figure()
        cmap = plt.get_cmap("tab20")
        col_idx = 0
        for name, data in stats["train-loss"].items():
            if name != "step":
                plt.plot(stats["train-loss"]["step"], stats["train-loss"][name],
                         label=name, color=cmap(col_idx))
                col_idx += 1
        plt.title("Training Loss")
        plt.xlabel("steps")
        plt.ylabel("CrossEntropyLoss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(STATS_OUTPUT_DIR + "/" + "train_loss.png", dpi=300)
        plt.close()
        # -- training accuracy --
        # -- top-1 --
        plt.figure()
        cmap = plt.get_cmap("tab20")
        col_idx = 0
        for name, data in stats["train-top1-acc"].items():
            if name != "step":
                plt.plot(stats["train-top1-acc"]["step"], stats["train-top1-acc"][name],
                         label=name, color=cmap(col_idx))
                col_idx += 1
        plt.title("Training Accuracy")
        plt.xlabel("steps")
        plt.ylabel("Top-1 Accuracy")
        plt.legend()
        plt.tight_layout()
        plt.savefig(STATS_OUTPUT_DIR + "/" + "train_top1.png", dpi=300)
        plt.close()
        # -- top-3 --
        plt.figure()
        cmap = plt.get_cmap("tab20")
        col_idx = 0
        for name, data in stats["train-top3-acc"].items():
            if name != "step":
                plt.plot(stats["train-top3-acc"]["step"], stats["train-top3-acc"][name],
                         label=name, color=cmap(col_idx))
                col_idx += 1
        plt.title("Training Accuracy")
        plt.xlabel("steps")
        plt.ylabel("Top-3 Accuracy")
        plt.legend()
        plt.tight_layout()
        plt.savefig(STATS_OUTPUT_DIR + "/" + "train_top3.png", dpi=300)
        plt.close()
        # -- evaluation accuracy --
        plt.figure()
        cmap = plt.get_cmap("tab20")
        col_idx = 0
        for name, data in stats["eval-sequence-length"].items():
            if name != "length":
                plt.plot(stats["eval-sequence-length"]["length"], stats["eval-sequence-length"][name],
                         label=name, color=cmap(col_idx))
                col_idx += 1
        plt.title("Evaluation Accuracy")
        plt.xlabel("sequence length")
        plt.ylabel("Top-1 Accuracy")
        plt.legend()
        plt.tight_layout()
        plt.savefig(STATS_OUTPUT_DIR + "/" + "eval_top1.png", dpi=300)
        plt.close()

        # -- visualise input-output examples --
        base_cmap = plt.cm.viridis
        # black for -1, viridis colors for 0, ..., 7
        all_colors = np.vstack(([0, 0, 0, 1], base_cmap(np.linspace(0, 1, 8))))
        cmap = ListedColormap(all_colors)

        norm = Normalize(vmin=-1, vmax=7)

        def print_samples(example_data, outfile_name):
            encoding_names = [s for s in example_data.keys() if s != "data_name"]
            n_images = len(example_data[str(encoding_names[0])])
            n_model = len(encoding_names)
            fig = plt.figure(figsize=(3*n_model+1, 3*n_images))
            gs = GridSpec(n_images, n_model + 1, fig, width_ratios=[1]*n_model + [0.2])
            axes = [[fig.add_subplot(gs[image_id, model_id])
                     for model_id in range(n_model)] for image_id in range(n_images)]
            im_for_colorbar = None
            for image_id in range(n_images):
                for model_id in range(n_model):
                    ax = axes[image_id][model_id]
                    sample_data = np.array(example_data[str(encoding_names[model_id])][image_id])
                    sample_data[sample_data == NUM_RELATIONS] = -1  # relevant if MASK_STYLE = "label"
                    im = ax.imshow(sample_data, cmap=cmap, norm=norm)
                    im_for_colorbar = im
                    ax.set_aspect("equal")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    # row labels
                    if image_id == 0:
                        ax.set_title(str(encoding_names[model_id]))
                    # column labels
                    if model_id == 0:
                        ax.set_ylabel(example_data["data_name"][image_id])
            # -- add colorbar --
            cax = fig.add_subplot(gs[:, -1])
            cbar = fig.colorbar(im_for_colorbar, cax=cax)
            cbar.set_ticks([(i + 0.5)/8*7 for i in range(-1, 8)])
            cbar.set_ticklabels(["ignored", "<-3", "-3", "-2", "-1", "1", "2", "3", ">3"])
            plt.savefig(STATS_OUTPUT_DIR + "/" + outfile_name, dpi=300)
            plt.close()

        print_samples(stats["eval-sample"], "eval_sample.png")
        print_samples(stats["eval-crop"], "eval_crop.png")
        print_samples(stats["train-sample"], "train_sample.png")
        print_samples(stats["train-crop"], "train_crop.png")
    print(f"Done. Stats saved to {STATS_OUTPUT_FILE}.")


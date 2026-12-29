"""
src/train.py — Full CycleGAN training script.
Run from project root: python -m src.train
"""
import os
import itertools
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from src.models import Generator, PatchDiscriminator, init_weights
from src.dataset import UnpairedCatDataset

# --- Config ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_EPOCHS = 100
BATCH_SIZE = 1
LR = 2e-4
LAMBDA_CYCLE = 10.0
LAMBDA_IDENTITY = 5.0
CHECKPOINT_DIR = "outputs/checkpoints"
SAMPLE_DIR = "outputs/samples"
SAVE_EVERY_N_EPOCHS = 5


def denormalize(tensor):
    """Reverse the [-1, 1] normalization back to [0, 1] so save_image writes a viewable PNG."""
    return tensor * 0.5 + 0.5


def main():
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(SAMPLE_DIR, exist_ok=True)

    print(f"Using device: {DEVICE}")

    # --- Data ---
    dataset = UnpairedCatDataset("data/russian_blue", "data/grumpy_cat", image_size=256)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, drop_last=True)

    # --- Models, moved to GPU/CPU ---
    G_AB = Generator().to(DEVICE)
    G_BA = Generator().to(DEVICE)
    D_A = PatchDiscriminator().to(DEVICE)
    D_B = PatchDiscriminator().to(DEVICE)

    for net in (G_AB, G_BA, D_A, D_B):
        init_weights(net)

    # --- Losses ---
    adversarial_loss = nn.MSELoss()
    cycle_loss = nn.L1Loss()
    identity_loss = nn.L1Loss()

    # --- Optimizers ---
    opt_G = torch.optim.Adam(
        itertools.chain(G_AB.parameters(), G_BA.parameters()), lr=LR, betas=(0.5, 0.999)
    )
    opt_D_A = torch.optim.Adam(D_A.parameters(), lr=LR, betas=(0.5, 0.999))
    opt_D_B = torch.optim.Adam(D_B.parameters(), lr=LR, betas=(0.5, 0.999))

    for epoch in range(1, NUM_EPOCHS + 1):
        for step, batch in enumerate(dataloader):
            real_A = batch["A"].to(DEVICE)
            real_B = batch["B"].to(DEVICE)

            patch_shape = D_A(real_A).shape
            real_label = torch.ones(patch_shape, device=DEVICE)
            fake_label = torch.zeros(patch_shape, device=DEVICE)

            # ---------- Generate fakes ----------
            fake_B = G_AB(real_A)
            fake_A = G_BA(real_B)

            # ---------- Update generators ----------
            opt_G.zero_grad()

            loss_G_AB_adv = adversarial_loss(D_B(fake_B), real_label)
            loss_G_BA_adv = adversarial_loss(D_A(fake_A), real_label)

            reconstructed_A = G_BA(fake_B)
            reconstructed_B = G_AB(fake_A)
            loss_cycle_A = cycle_loss(reconstructed_A, real_A)
            loss_cycle_B = cycle_loss(reconstructed_B, real_B)

            loss_identity_A = identity_loss(G_BA(real_A), real_A)
            loss_identity_B = identity_loss(G_AB(real_B), real_B)

            total_G_loss = (
                loss_G_AB_adv + loss_G_BA_adv
                + LAMBDA_CYCLE * (loss_cycle_A + loss_cycle_B)
                + LAMBDA_IDENTITY * (loss_identity_A + loss_identity_B)
            )
            total_G_loss.backward()
            opt_G.step()

            # ---------- Update D_A ----------
            opt_D_A.zero_grad()
            loss_D_A_real = adversarial_loss(D_A(real_A), real_label)
            loss_D_A_fake = adversarial_loss(D_A(fake_A.detach()), fake_label)
            loss_D_A = (loss_D_A_real + loss_D_A_fake) * 0.5
            loss_D_A.backward()
            opt_D_A.step()

            # ---------- Update D_B ----------
            opt_D_B.zero_grad()
            loss_D_B_real = adversarial_loss(D_B(real_B), real_label)
            loss_D_B_fake = adversarial_loss(D_B(fake_B.detach()), fake_label)
            loss_D_B = (loss_D_B_real + loss_D_B_fake) * 0.5
            loss_D_B.backward()
            opt_D_B.step()

            if step % 20 == 0:
                print(
                    f"Epoch [{epoch}/{NUM_EPOCHS}] Step [{step}] "
                    f"loss_G: {total_G_loss.item():.4f} "
                    f"loss_D_A: {loss_D_A.item():.4f} loss_D_B: {loss_D_B.item():.4f}"
                )

        # ---------- End of epoch: save a sample image pair ----------
        with torch.no_grad():
            sample_path = os.path.join(SAMPLE_DIR, f"epoch_{epoch:03d}.png")
            comparison = torch.cat([
                denormalize(real_A), denormalize(fake_B),
                denormalize(real_B), denormalize(fake_A),
            ], dim=0)
            save_image(comparison, sample_path, nrow=2)

        # ---------- Periodic checkpoint ----------
        if epoch % SAVE_EVERY_N_EPOCHS == 0:
            torch.save(G_AB.state_dict(), os.path.join(CHECKPOINT_DIR, f"G_AB_epoch{epoch}.pth"))
            torch.save(G_BA.state_dict(), os.path.join(CHECKPOINT_DIR, f"G_BA_epoch{epoch}.pth"))
            print(f"Saved checkpoint at epoch {epoch}")


if __name__ == "__main__":
    main()
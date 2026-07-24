"""CLI entry point for the Spatio-Temporal GNN cross-asset pipeline.

Runs the full pipeline end-to-end:

    generate synthetic prices  ->  build dynamic graphs + dataset
    ->  walk-forward train/validate the GAT+GRU model
    ->  report out-of-sample Rank IC.

Run with defaults:  ``python main.py``
"""

from __future__ import annotations

import dataclasses

import click
import numpy as np

from src.config import CONFIG
from src.data.dataset import CrossAssetDataset
from src.data.generator import generate_prices
from src.training.engine import walk_forward_validate


@click.command()
@click.option("--num-assets", default=CONFIG.num_assets, show_default=True, help="Universe size.")
@click.option("--num-days", default=CONFIG.num_days, show_default=True, help="Trading days to simulate.")
@click.option("--epochs", default=CONFIG.epochs, show_default=True, help="Training epochs per fold.")
@click.option("--n-splits", default=CONFIG.n_splits, show_default=True, help="Walk-forward folds.")
@click.option("--seed", default=CONFIG.seed, show_default=True, help="Random seed.")
def main(num_assets: int, num_days: int, epochs: int, n_splits: int, seed: int) -> None:
    """Generate synthetic data, train the ST-GNN, and print out-of-sample IC."""
    cfg = dataclasses.replace(
        CONFIG,
        num_assets=num_assets,
        num_days=num_days,
        epochs=epochs,
        n_splits=n_splits,
        seed=seed,
    )

    click.secho("1/3  Generating synthetic cross-asset prices...", fg="cyan")
    prices = generate_prices(cfg)
    click.echo(f"     prices: {prices.height} days x {cfg.num_assets} assets")

    click.secho("2/3  Building dynamic graphs + dataset...", fg="cyan")
    dataset = CrossAssetDataset(prices, cfg)
    click.echo(f"     dataset: {len(dataset)} daily graph samples")

    click.secho("3/3  Walk-forward training + validation...", fg="cyan")
    results = walk_forward_validate(dataset, cfg)

    click.echo("\n  fold | train | val  | Rank IC | Pearson IC")
    click.echo("  -----+-------+------+---------+-----------")
    for r in results:
        click.echo(
            f"   {r.fold:>2}  | {r.train_size:>5} | {r.val_size:>4} |"
            f"  {r.rank_ic:+.4f} |  {r.pearson_ic:+.4f}"
        )

    mean_ric = float(np.mean([r.rank_ic for r in results]))
    mean_pic = float(np.mean([r.pearson_ic for r in results]))
    click.secho(
        f"\n  Mean out-of-sample Rank IC:    {mean_ric:+.4f}", fg="green", bold=True
    )
    click.secho(f"  Mean out-of-sample Pearson IC: {mean_pic:+.4f}", fg="green")


if __name__ == "__main__":
    main()

import click
import logging

from .cli import search
from .cli import models
from .cli import train


@click.group()
@click.pass_context
@click.option("--config", type=click.Path(exists=True, file_okay=True, readable=True), help="Configuration file")
@click.option("--exp", type=str, help="Experiment name")
@click.option("--out", default="~/.ecg_nas", type=click.Path(dir_okay=True, writable=True), help="Output directory")
@click.option('--log-dir', type=click.Path(dir_okay=True, writable=True), help="Directory to save log file (defaults to experiment dir)")
def cli(ctx, config: str, exp: str, out: str, log_dir: str) -> None:
    """
    ECG Neural Architecture Search (NAS) CLI.
    For detailed help, use `ecg_nas COMMAND --help`.
    """
    ctx.ensure_object(dict)
    ctx.obj["config_file"] = config
    ctx.obj["exp"] = exp
    ctx.obj["out"] = out

    if log_dir is not None:
        ctx.obj["log_dir"] = log_dir

    # Set up logging
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )

# Initial stubs for the subcommands. These will be implemented in the next steps.
cli.add_command(search)
cli.add_command(models)
cli.add_command(train)

if __name__ == "__main__":
    cli(obj={})

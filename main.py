import typer

from play import play
from train import train

app = typer.Typer()
app.command()(train)
app.command()(play)


if __name__ == "__main__":
    app()

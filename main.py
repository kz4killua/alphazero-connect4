import typer

from play import play
from train import train

app = typer.Typer()
app.command()(train)
app.command()(play)


@app.callback()
def main():
    pass


if __name__ == "__main__":
    app()

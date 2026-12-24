import typer

from train import train

app = typer.Typer()
app.command()(train)


@app.callback()
def main():
    pass


if __name__ == "__main__":
    app()

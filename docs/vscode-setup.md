# Editing the project in VS Code

VS Code is the recommended editor for this project. It opens Jupyter notebooks directly, so you do not need a separate notebook application.

This page covers installing the editor and its extensions. Connecting VS Code to a Jupyter server, and running the notebook against the project's pinned environment, are documented separately once that environment lands.

## Install VS Code

Download it from [code.visualstudio.com/download](https://code.visualstudio.com/download) and pick the build for your platform:

- **macOS**: download the `.zip`, unzip it, and drag `Visual Studio Code.app` into `/Applications`.
- **Windows**: download and run the User Installer `.exe`, accepting the default options.
- **Linux**: download the `.deb` or `.rpm` for your distribution and install it with your package manager.

## Install the recommended extensions

Open this repository as a folder in VS Code (`File > Open Folder...`). VS Code reads `.vscode/extensions.json` and offers to install the extensions this project uses.

If you miss that prompt, open the Extensions view (`Cmd+Shift+X` on macOS, `Ctrl+Shift+X` elsewhere), type `@recommended` in the search box, and install what is listed. The [extension marketplace documentation](https://code.visualstudio.com/docs/editor/extension-marketplace) covers the view in more detail.

Four extensions are recommended:

| Extension | What it gives you |
| --- | --- |
| **Python** (`ms-python.python`) | Python language support and interpreter selection, which is how VS Code finds the environment to run code in. It installs Pylance and the debugger alongside it. |
| **Jupyter** (`ms-toolsai.jupyter`) | The notebook editor itself: opening `.ipynb` files, running cells, and choosing a kernel. It installs the output renderers as part of the same pack. |
| **Data Wrangler** (`ms-toolsai.datawrangler`) | A point-and-click view of a pandas DataFrame or a CSV file, with summary statistics and filtering. Useful if you would rather inspect the data than write code to inspect it. |
| **Rainbow CSV** (`mechatroner.rainbow-csv`) | Colors CSV columns so a wide file stays readable, and supports querying a file without loading it into Python. The project ships CSV data and a data dictionary describing it. |

The first two install their own companion extensions, so the list above is the whole set of choices.

## A note on extension versions

VS Code does not support pinning extension versions from `.vscode/extensions.json`. The file lists extension identifiers only, with no version field, so everyone gets whatever the marketplace currently serves and extensions update themselves.

If an update ever breaks the notebook, you can return to an earlier release: right-click the extension in the Extensions view and choose **Install Another Version**, or run `code --install-extension ms-python.python@<version>` from a terminal. Please say so in the team channel if you have to do this, so we can record the version that worked.

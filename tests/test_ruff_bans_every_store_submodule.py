import pkgutil
import tomllib

from tests import REPO_ROOT


def test_ruffs_banned_api_names_exactly_the_modules_of_tcip_store() -> None:
    """``ruff.toml``'s banned-api entries under ``tcip_store`` are exactly the package's modules.

    The modules are every module and subpackage ``pkgutil`` finds in the package's source folder,
    its ``__init__`` aside, so TID251 refuses an import of any of them outside the package.
    """
    config = tomllib.loads(
        (REPO_ROOT / "ruff.toml").read_text(encoding="utf-8")
    )
    banned = config["lint"]["flake8-tidy-imports"]["banned-api"]
    package = REPO_ROOT / "packages" / "tcip-store" / "src" / "tcip_store"

    assert sorted(
        name for name in banned if name.startswith("tcip_store.")
    ) == sorted(
        f"tcip_store.{module.name}"
        for module in pkgutil.iter_modules([str(package)])
    )

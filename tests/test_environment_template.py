import ast
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")
ENV_HELPERS = {"env_str", "env_int", "env_bool", "_env"}
COMPOSE_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)")


def compose_environment_keys() -> set[str]:
    """Return the variables that Docker Compose reads from .env."""
    text = (ROOT / "docker-compose.data.yml").read_text(encoding="utf-8")
    return set(COMPOSE_VARIABLE.findall(text))


def environment_file_keys(path: Path) -> list[str]:
    return [
        match.group(1)
        for line in path.read_text(encoding="utf-8").splitlines()
        if (match := ASSIGNMENT.match(line))
    ]


def is_os_environ(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def runtime_environment_keys() -> set[str]:
    keys: set[str] = set()
    for base in (ROOT / "src", ROOT / "scripts"):
        for path in base.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and node.args:
                    argument = node.args[0]
                    if not (
                        isinstance(argument, ast.Constant)
                        and isinstance(argument.value, str)
                    ):
                        continue
                    helper_call = (
                        isinstance(node.func, ast.Name)
                        and node.func.id in ENV_HELPERS
                    )
                    environ_get = (
                        isinstance(node.func, ast.Attribute)
                        and node.func.attr == "get"
                        and is_os_environ(node.func.value)
                    )
                    getenv_call = (
                        isinstance(node.func, ast.Attribute)
                        and node.func.attr == "getenv"
                        and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "os"
                    )
                    if helper_call or environ_get or getenv_call:
                        keys.add(argument.value)
                elif isinstance(node, ast.Subscript) and is_os_environ(node.value):
                    if isinstance(node.slice, ast.Constant) and isinstance(
                        node.slice.value, str
                    ):
                        keys.add(node.slice.value)
    return keys


def test_environment_example_exactly_covers_the_runtime_configuration_surface():
    example_keys = environment_file_keys(ROOT / ".env.example")

    assert len(example_keys) == len(set(example_keys)), "duplicate .env.example keys"
    assert set(example_keys) == runtime_environment_keys() | compose_environment_keys()


def test_local_environment_matches_the_example_key_set_when_present():
    local_environment = ROOT / ".env"
    if not local_environment.exists():
        return

    local_keys = environment_file_keys(local_environment)
    example_keys = environment_file_keys(ROOT / ".env.example")
    assert len(local_keys) == len(set(local_keys)), "duplicate .env keys"
    assert set(local_keys) == set(example_keys)

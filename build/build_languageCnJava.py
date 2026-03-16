from tree_sitter import Language

Language.build_library(
    # Output DLL
    r"D:\project\build\languages.dll",

    # Grammar repos
    [
        r"D:\tree-sitter-java",
        r"D:\tree-sitter-c",
    ]
)
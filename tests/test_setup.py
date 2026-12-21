"""A first test that only checks the project is installed correctly.

If this passes, Python can find the bailrag package and pytest is working.
"""


def test_package_imports():
    import bailrag
    import bailrag.ingest

    assert bailrag.__doc__ is not None

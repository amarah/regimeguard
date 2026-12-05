"""Small adapters shared by the Streamlit dashboard."""


def run_with_error_boundary(operation, *args, on_error, on_stop, **kwargs):
    """Show expected analysis errors without hiding programming failures."""
    try:
        return operation(*args, **kwargs)
    except ValueError as error:
        on_error(str(error))
        on_stop()


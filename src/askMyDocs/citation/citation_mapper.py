def map_citations(sources, validation):
    """Return only the sources the answer actually cites, numbered as in the final answer."""
    by_id = {source["id"]: source for source in sources}
    used = [
        {**by_id[old], "id": new}
        for old, new in validation["citation_map"].items()
    ]
    return sorted(used, key=lambda source: source["id"])

def format_sources(used_sources):
    """Format only cited sources for terminal output."""

    if not used_sources:
        return ""

    lines = ["Sources:"]

    for source in used_sources:
        source_id = source["id"]
        name = source.get("source", "Unknown")
        page = source.get("page")
        source_type = source.get("type", "document")

        if source_type == "web":
            url = source.get("url", "")
            lines.append(f"  [{source_id}] {name}")
            if url:
                lines.append(f"       URL: {url}")
        else:
            page_label = f", p. {page}" if page else ""
            lines.append(f"  [{source_id}] {name}{page_label}")

    return "\n".join(lines)
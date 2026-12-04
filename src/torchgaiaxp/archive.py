"""ESA Gaia Archive TAP/ADQL and DataLink HTTPS client (stdlib only, no astroquery required)."""

from __future__ import annotations

import gzip
import http.cookiejar
import io
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from .io import (
    XPBatch,
    read_avro,
    read_fits,
    read_parquet,
    read_votable,
    read_xp_continuous,
    read_zip,
)

DEFAULT_ARCHIVE_SERVER = "https://gea.esac.esa.int/"


def validate_source_ids(source_ids) -> list[int]:
    """Validate and normalize an iterable of Gaia ``source_id`` integers."""
    if isinstance(source_ids, (str, bytes)):
        raise TypeError("source_ids must be an iterable of integer source IDs, not a string")
    out: list[int] = []
    for raw in source_ids:
        if isinstance(raw, (bool, np.bool_)):
            raise TypeError(f"invalid source_id {raw!r}: booleans are not valid source IDs")
        if isinstance(raw, (float, np.floating)):
            raise TypeError(f"invalid source_id {raw!r}: floats are not valid source IDs")
        if isinstance(raw, (int, np.integer)):
            out.append(int(raw))
        elif isinstance(raw, str):
            s = raw.strip()
            if not s or (s[0] == "-" and not s[1:].isdigit()) or (s[0] != "-" and not s.isdigit()):
                raise ValueError(f"invalid source_id string {raw!r}")
            out.append(int(s))
        else:
            raise TypeError(f"invalid source_id type {type(raw).__name__}")
    if not out:
        raise ValueError("source_ids must not be empty")
    return out


def _read_credentials_file(path: str | Path) -> tuple[str, str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    non_empty = [line.strip() for line in lines if line.strip()]
    if len(non_empty) < 2:
        raise ValueError(f"credentials_file {path!r} must contain username and password lines")
    return non_empty[0], non_empty[1]


def _release_key(release: str) -> str:
    return release.strip().lower().removeprefix("gaia ")


def _archive_release_label(release: str | None) -> str:
    return f"Gaia {_release_key(release or 'dr3').upper()}"


def _query_source_ids(raw: bytes, content_type: str = "") -> list[int]:
    """Extract source IDs from a TAP CSV result, including aliased ID columns."""
    import pyarrow.csv as pacsv

    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    if raw.lstrip().startswith(b"<") or "html" in content_type.lower():
        raise ValueError("Gaia TAP did not return a CSV table")
    table = pacsv.read_csv(io.BytesIO(raw))
    for name in table.column_names:
        if re.sub(r"[-_ ]", "", name.lower()) in ("sourceid", "srcid"):
            return validate_source_ids(table[name].to_pylist())
    raise ValueError("ADQL query result must contain a 'source_id' or 'src_id' column")


def _decode_archive_payload(raw: bytes, content_type: str = "") -> XPBatch:
    ct = content_type.lower()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    if raw[:2] == b"PK":
        return read_zip(raw)
    if raw[:4] == b"PAR1" or "parquet" in ct:
        return read_parquet(raw)
    if raw.startswith(b"Obj\x01") or "avro" in ct:
        return read_avro(raw)
    head = raw[:512].lstrip()
    if b"<html" in head.lower() or "html" in ct:
        raise ValueError("Gaia Archive returned HTML instead of an XP data product")
    if head.startswith(b"SIMPLE  =") or "fits" in ct:
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".fits") as tmp:
            tmp.write(raw)
            tmp.flush()
            return read_fits(tmp.name)
    if head.startswith(b"<?xml") or b"<VOTABLE" in head or "votable" in ct or "xml" in ct:
        return read_votable(raw)
    return read_xp_continuous(raw)


class GaiaArchiveClient:
    """Minimal HTTPS session for ESA Gaia Archive TAP/ADQL and DataLink endpoints."""

    def __init__(
        self,
        *,
        archive_server: str = DEFAULT_ARCHIVE_SERVER,
        username: str | None = None,
        password: str | None = None,
        credentials_file: str | Path | None = None,
        timeout: float = 120.0,
    ) -> None:
        base = archive_server.rstrip("/") + "/"
        self.base_url = base
        self.timeout = float(timeout)
        self._jar = http.cookiejar.CookieJar()
        self._opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self._jar))
        self._logged_in = False

        if credentials_file is not None and (username is not None or password is not None):
            raise ValueError("Provide either username/password or credentials_file, not both")
        if credentials_file is not None:
            username, password = _read_credentials_file(credentials_file)
        if (username is None) != (password is None):
            raise ValueError("Provide both username and password to authenticate with the Gaia Archive")
        if username is not None and password is not None:
            self.login(username, password)

    def _request(
        self,
        url: str,
        *,
        data: dict[str, str] | list[tuple[str, str]] | None = None,
    ) -> tuple[bytes, str]:
        encoded = None if data is None else urllib.parse.urlencode(data).encode("utf-8")
        req = urllib.request.Request(url, data=encoded, method="POST" if encoded is not None else "GET")
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                ctype = resp.headers.get("Content-Type", "")
                return resp.read(), ctype
        except urllib.error.HTTPError as exc:
            with exc:
                body = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"Gaia Archive HTTP {exc.code} from {url}: {body}") from exc

    def login(self, username: str, password: str) -> None:
        """Authenticate against ESA Cosmos / Gaia TAP CAS."""
        credentials = {"username": username, "password": password}
        for service in ("tap-server", "data-server"):
            login_url = urllib.parse.urljoin(self.base_url, f"{service}/login")
            self._request(login_url, data=credentials)
        self._logged_in = True

    def fetch_source_ids(
        self,
        source_ids,
        *,
        release: str | None = "dr3",
        retrieval_type: str | None = None,
        data_structure: str = "DATAMODEL_GAIA",
        format: str = "csv",
        data_release: str | None = None,
        chunk_size: int = 5000,
    ) -> XPBatch:
        """Download continuous XP spectra from Gaia DataLink for integer source IDs."""
        from .io import concat_batches

        rel = _release_key(data_release or release or "dr3")
        product = retrieval_type or ("MEAN_SPECTRUM_XP" if rel == "dr4" else "XP_CONTINUOUS")
        payloads = self._fetch_source_payloads(
            source_ids,
            release=release,
            retrieval_type=product,
            data_structure=data_structure,
            format=format,
            data_release=data_release,
            chunk_size=chunk_size,
        )

        batches: list[XPBatch] = []
        for raw, ctype in payloads:
            batch = _decode_archive_payload(raw, ctype)
            if len(batch) > 0:
                if batch.release is None and rel in ("dr3", "dr4"):
                    batch.release = rel
                batches.append(batch)
        if not batches:
            raise ValueError(f"No {product} data found for the given source IDs.")
        return concat_batches(batches)

    def _fetch_source_payloads(
        self,
        source_ids,
        *,
        release: str | None,
        retrieval_type: str,
        data_structure: str = "DATAMODEL_GAIA",
        format: str = "csv",
        data_release: str | None = None,
        chunk_size: int = 5000,
    ):
        ids = validate_source_ids(source_ids)
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        server_release = data_release or _archive_release_label(release)
        dl_url = urllib.parse.urljoin(self.base_url, "data-server/data")
        for start in range(0, len(ids), chunk_size):
            yield self._request(
                dl_url,
                data={
                    "ID": ",".join(map(str, ids[start : start + chunk_size])),
                    "RELEASE": server_release,
                    "RETRIEVAL_TYPE": retrieval_type,
                    "DATA_STRUCTURE": data_structure,
                    "FORMAT": format,
                    "VALID_DATA": "true",
                    "USE_ZIP_ALWAYS": "true",
                },
            )

    def _query_payload(self, query: str, *, format: str = "csv") -> tuple[bytes, str]:
        if not isinstance(query, str) or not query.strip().lower().startswith("select"):
            raise ValueError("ADQL query must start with SELECT")
        tap_url = urllib.parse.urljoin(self.base_url, "tap-server/tap/sync")
        return self._request(
            tap_url,
            data={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": format, "QUERY": query.strip()},
        )

    def fetch_adql(
        self,
        query: str,
        *,
        release: str | None = "dr3",
        retrieval_type: str | None = None,
        data_structure: str = "DATAMODEL_GAIA",
        data_release: str | None = None,
        format: str = "csv",
    ) -> XPBatch:
        """Run an ADQL query, using CSV for any source-ID-only selection."""
        from ._assets import parse_release

        raw, ctype = self._query_payload(query, format=format)
        try:
            batch = _decode_archive_payload(raw, ctype)
        except KeyError as exc:
            if format.lower() not in ("csv", "text/csv"):
                raise ValueError("ADQL source-ID-only results require format='csv'") from exc
            return self.fetch_source_ids(
                _query_source_ids(raw, ctype),
                release=release,
                retrieval_type=retrieval_type,
                data_structure=data_structure,
                format=format,
                data_release=data_release,
            )
        if batch.release is None:
            batch.release = parse_release(data_release or release)
        return batch


def fetch_source_ids(
    source_ids,
    *,
    release: str | None = "dr3",
    username: str | None = None,
    password: str | None = None,
    credentials_file: str | Path | None = None,
    archive_server: str = DEFAULT_ARCHIVE_SERVER,
    retrieval_type: str | None = None,
    data_release: str | None = None,
    format: str = "csv",
) -> XPBatch:
    """Fetch Gaia Archive XP spectra by source IDs without ``gaiaxpy`` or ``astroquery``."""
    client = GaiaArchiveClient(
        archive_server=archive_server,
        username=username,
        password=password,
        credentials_file=credentials_file,
    )
    return client.fetch_source_ids(
        source_ids,
        release=release,
        retrieval_type=retrieval_type,
        format=format,
        data_release=data_release,
    )


def fetch_adql(
    query: str,
    *,
    release: str | None = "dr3",
    username: str | None = None,
    password: str | None = None,
    credentials_file: str | Path | None = None,
    archive_server: str = DEFAULT_ARCHIVE_SERVER,
    retrieval_type: str | None = None,
    data_release: str | None = None,
    format: str = "csv",
) -> XPBatch:
    """Run an ADQL query against ESA Gaia TAP/DataLink without ``gaiaxpy`` or ``astroquery``."""
    client = GaiaArchiveClient(
        archive_server=archive_server,
        username=username,
        password=password,
        credentials_file=credentials_file,
    )
    return client.fetch_adql(
        query,
        release=release,
        retrieval_type=retrieval_type,
        data_release=data_release,
        format=format,
    )

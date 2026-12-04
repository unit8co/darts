"""
Dataset Loader
--------------
"""

import hashlib
import os
import shutil
import tempfile
import time
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from darts import TimeSeries
from darts.logging import get_logger

logger = get_logger(__name__)


@dataclass
class DatasetLoaderMetadata:
    # name of the dataset file, including extension
    name: str
    # uri of the dataset, expects a publicly available file
    uri: str
    # md5 hash of the file to be downloaded
    hash: str
    # used to parse the dataset file
    header_time: str | None
    # used to convert the string date to pd.Datetime
    # https://docs.python.org/3/library/datetime.html#strftime-and-strptime-behavior
    format_time: str | None = None
    # used to indicate the freq when we already know it
    freq: str | None = None
    # a custom function handling non-csv based datasets
    pre_process_zipped_csv_fn: Callable | None = None
    # a custom function handling csv based datasets
    pre_process_csv_fn: Callable | None = None
    # multivariate
    multivariate: bool | None = None
    # Resource limits apply to each download and to the selected ZIP members in total.
    max_download_bytes: int = 1024**3
    max_extracted_bytes: int = 4 * 1024**3
    archive_members: tuple[str, ...] | None = None


class DatasetLoadingException(BaseException):
    pass


class DatasetLoader(ABC):
    """
    Class that downloads a dataset and caches it locally.
    Assumes that the file can be downloaded (i.e. publicly available via a URI)
    """

    _DEFAULT_DIRECTORY = Path(os.path.join(Path.home(), Path(".darts/datasets/")))

    def __init__(self, metadata: DatasetLoaderMetadata, root_path: Path | None = None):
        self._metadata: DatasetLoaderMetadata = metadata
        if root_path is None:
            self._root_path: Path = DatasetLoader._DEFAULT_DIRECTORY
        else:
            self._root_path: Path = root_path

    def load(self) -> TimeSeries:
        """
        Load the dataset in memory, as a TimeSeries.
        Downloads the dataset if it is not present already

        Raises
        ------
        DatasetLoadingException
            If loading fails (MD5 Checksum is invalid, Download failed, Reading from disk failed)

        Returns
        -------
        time_series: TimeSeries
            A TimeSeries object that contains the dataset
        """
        if not self._is_already_downloaded():
            if self._metadata.uri.endswith(".zip"):
                self._download_zip_dataset(self._get_path_dataset())
            else:
                self._download_dataset(self._get_path_dataset())
        self._check_dataset_integrity_or_raise(self._get_path_dataset())

        return self._load_from_disk(self._get_path_dataset(), self._metadata)

    def _check_dataset_integrity_or_raise(self, path: Path):
        """
        Ensures that the dataset exists and its MD5 checksum matches the expected hash.

        Raises
        -------
        DatasetLoadingException
            if checks fail

        Returns
        -------
        """
        if not path.is_file():
            raise DatasetLoadingException(
                f"Checking md5 checksum of a absent file: {path}"
            )

        with open(path, "rb") as f:
            md5_hash = hashlib.file_digest(f, "md5").hexdigest()
            if md5_hash != self._metadata.hash:
                raise DatasetLoadingException(
                    f"Expected hash for {path}: {self._metadata.hash}, got: {md5_hash}"
                )

    def _download_to(self, destination):
        deadline = time.monotonic() + 1800
        size = 0
        with requests.get(
            self._metadata.uri, stream=True, timeout=(10, 60)
        ) as response:
            response.raise_for_status()
            for chunk in response.iter_content(chunk_size=64 * 1024):
                size += len(chunk)
                if size > self._metadata.max_download_bytes:
                    raise DatasetLoadingException(
                        "Dataset exceeds the download size limit."
                    )
                if time.monotonic() > deadline:
                    raise DatasetLoadingException(
                        "Dataset download exceeded the time limit."
                    )
                destination.write(chunk)

    def _extract_dataset(self, archive: zipfile.ZipFile, directory: str):
        members = archive.infolist()
        if len(members) > 10000:
            raise DatasetLoadingException("Dataset ZIP contains too many entries.")
        if self._metadata.archive_members is not None:
            members = [archive.getinfo(name) for name in self._metadata.archive_members]
        # ZipExtFile bounds each member's output to its ZipInfo.file_size.
        if (
            sum(member.file_size for member in members)
            > self._metadata.max_extracted_bytes
        ):
            raise DatasetLoadingException(
                "Dataset ZIP exceeds the extracted size limit."
            )
        archive.extractall(directory, members=members)

    def _download_dataset(self, path: Path):
        """
        Downloads the dataset in the root_path directory

        Raises
        -------
        DatasetLoadingException
            if downloading or writing the file to disk fails

        Returns
        -------
        """
        if self._metadata.pre_process_zipped_csv_fn:
            logger.warning(
                "Loading a CSV file does not use the pre_process_zipped_csv_fn"
            )
        os.makedirs(self._root_path, exist_ok=True)
        try:
            with tempfile.TemporaryFile() as download:
                self._download_to(download)
                download.seek(0)
                with open(path, "wb") as f:
                    shutil.copyfileobj(download, f)
        except Exception as e:
            raise DatasetLoadingException(
                "Could not download the dataset. Reason: " + e.__repr__()
            ) from None

        if self._metadata.pre_process_csv_fn is not None:
            self._metadata.pre_process_csv_fn(path)

    def _download_zip_dataset(self, path: Path):
        if self._metadata.pre_process_csv_fn:
            logger.warning("Loading a ZIP file does not use the pre_process_csv_fn")

        os.makedirs(self._root_path, exist_ok=True)
        try:
            with tempfile.TemporaryFile() as tf:
                self._download_to(tf)
                with tempfile.TemporaryDirectory() as td:
                    with zipfile.ZipFile(tf, "r") as zip_ref:
                        self._extract_dataset(zip_ref, td)
                        self._metadata.pre_process_zipped_csv_fn(td, path)
        except Exception as e:
            raise DatasetLoadingException(
                "Could not download the dataset. Reason: " + e.__repr__()
            ) from None

    @abstractmethod
    def _load_from_disk(
        self, path_to_file: Path, metadata: DatasetLoaderMetadata
    ) -> TimeSeries:
        """
        Given a Path to the file and a DataLoaderMetadata object, return a TimeSeries
        One can assume that the file exists and its MD5 checksum has been verified before this function is called

        Parameters
        ----------
        path_to_file: Path
            A Path object where the dataset is located
        metadata: Metadata
            The dataset's metadata

        Returns
        -------
        time_series: TimeSeries
            a TimeSeries object that contains the whole dataset
        """
        pass

    def _get_path_dataset(self) -> Path:
        return Path(os.path.join(self._root_path, self._metadata.name))

    def _is_already_downloaded(self) -> bool:
        return os.path.isfile(self._get_path_dataset())

    def _format_time_column(self, df):
        df[self._metadata.header_time] = pd.to_datetime(
            df[self._metadata.header_time],
            format=self._metadata.format_time,
            errors="raise",
        )
        return df


class DatasetLoaderCSV(DatasetLoader):
    def __init__(self, metadata: DatasetLoaderMetadata, root_path: Path | None = None):
        super().__init__(metadata, root_path)

    def _load_from_disk(
        self, path_to_file: Path, metadata: DatasetLoaderMetadata
    ) -> TimeSeries | list[TimeSeries]:
        df = pd.read_csv(path_to_file)
        if metadata.header_time is not None:
            df = self._format_time_column(df)
            series = TimeSeries.from_dataframe(
                df=df, time_col=metadata.header_time, freq=metadata.freq
            )
        else:
            df.sort_index(inplace=True)
            series = TimeSeries.from_dataframe(df)

        if (
            self._metadata.multivariate is not None
            and self._metadata.multivariate is False
        ):
            try:
                series = self._to_multi_series(series.to_dataframe())
            except Exception as e:
                raise DatasetLoadingException(
                    "Could not convert to multi-series. Reason:" + e.__repr__()
                ) from None

        return series

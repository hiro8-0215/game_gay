"""Durable checkpoint persistence; does not change learning or random state."""

import logging
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import torch


def validate_checkpoint_file(path):
    with zipfile.ZipFile(path) as archive:
        if not any(name.endswith('/data.pkl') for name in archive.namelist()):
            raise ValueError(f'Not a PyTorch checkpoint: {path}')
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f'Checkpoint CRC failed: {path}: {bad}')


def durable_torch_save(checkpoint, filepath, *, keep_previous=False):
    filepath = Path(filepath)
    descriptor, temporary = tempfile.mkstemp(
        prefix=filepath.name, suffix='.tmp', dir=filepath.parent
    )
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            torch.save(checkpoint, handle)
            handle.flush()
            os.fsync(handle.fileno())
        validate_checkpoint_file(temporary)
        backup_valid = keep_previous and filepath.exists()
        if backup_valid:
            # Never replace the recovery copy with an already damaged file.
            try:
                validate_checkpoint_file(filepath)
            except (OSError, ValueError, zipfile.BadZipFile):
                backup_valid = False
                logging.getLogger(__name__).warning(
                    'Preserving previous backup instead of copying damaged %s', filepath
                )
        if backup_valid:
            backup_descriptor, backup_temporary = tempfile.mkstemp(
                prefix=filepath.name, suffix='.backup.tmp', dir=filepath.parent
            )
            try:
                with open(filepath, 'rb') as source, os.fdopen(backup_descriptor, 'wb') as dest:
                    shutil.copyfileobj(source, dest, length=1024 * 1024)
                    dest.flush()
                    os.fsync(dest.fileno())
                validate_checkpoint_file(backup_temporary)
                os.replace(backup_temporary, str(filepath) + '.previous')
            finally:
                if os.path.exists(backup_temporary):
                    os.unlink(backup_temporary)
        os.replace(temporary, filepath)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def restart_load_path(filepath):
    filepath = Path(filepath)
    if filepath.name != 'best.pth.tar':
        return filepath
    try:
        validate_checkpoint_file(filepath)
        return filepath
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        previous = Path(str(filepath) + '.previous')
        if not previous.exists():
            raise RuntimeError(
                f'Restart checkpoint is damaged and no full-state backup exists: {filepath}'
            ) from exc
        validate_checkpoint_file(previous)
        logging.getLogger(__name__).warning(
            'Damaged restart checkpoint; recovering full training state from %s', previous
        )
        return previous

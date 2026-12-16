"""Run the existing chunked attribute engine on a configured survey pair."""

from tempfile import TemporaryDirectory

from ..data_ingest.survey_pair import open_survey_pair
from .full_field import run_full_field_attributes
from .provenance import configuration_fingerprint


def run_survey_pair_attributes(config, output_root, *, scratch_dir=None, window_samples=9):
    with TemporaryDirectory(prefix="rtm-survey-pair-", dir=scratch_dir) as temporary:
        with open_survey_pair(config, hash_sources=True) as pair:
            baseline, monitor, missing = pair.read(scratch=temporary)
        report = {**pair.report, "inline_ids": pair.inline_ids.tolist(),
                  "crossline_ids": pair.crossline_ids.tolist()}
        identity = configuration_fingerprint(report)
        return run_full_field_attributes(
            baseline, monitor, missing, output_root, source_identity=identity,
            source_identity_details=report, window_samples=window_samples,
        )

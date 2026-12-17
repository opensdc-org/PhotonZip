#pragma once

// Current HDF5 filter IDs used by this repository.
// `H5Z_FILTER_MANS_ID` is the ID The HDF Group registered for MANS.
// [PhotonZip] 32035 instead of 32032, which is registered to BitRound.
// The remaining IDs stay in the local/internal-use range.
#define H5Z_FILTER_MANS_ID 32035
#define H5Z_FILTER_NONE_ID 32769
#define H5Z_FILTER_MANS_ORIGINAL_ID 32770

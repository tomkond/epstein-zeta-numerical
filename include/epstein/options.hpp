/**
 * @file options.hpp
 * @brief Command-line parsing for the numerical executable.
 */
#pragma once

#include "epstein/model.hpp"

namespace epstein {

/** Print the supported command-line options. */
void print_usage(const char* executable_name);

/** Parse and validate command-line options. */
Options parse_options(int argc, char** argv);

}  // namespace epstein

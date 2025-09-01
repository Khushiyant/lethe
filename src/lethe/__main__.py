#!/usr/bin/env python3
"""
Command-line interface for Lethe ML - Machine Unlearning Library
"""

import argparse
import sys
import logging

try:
    from importlib.metadata import version
    __version__ = version("lethe-ml")
except (ImportError, Exception):
    __version__ = "unknown"

from .utils.utils import setup_logging


def create_parser():
    """Create command line argument parser"""
    parser = argparse.ArgumentParser(
        prog="lethe-ml",
        description="Lethe ML - Comprehensive Machine Unlearning Library",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  lethe-ml --version                Show version

        """
    )
    
    parser.add_argument(
        "--version", 
        action="version", 
        version=f"lethe-ml {__version__}"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    
    parser.add_argument(
        "--log-file",
        type=str,
        help="Path to log file"
    )
    
    return parser

def main():
    """Main entry point for CLI"""
    parser = create_parser()
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging(level=log_level, log_file=args.log_file)
    
    logger = logging.getLogger("lethe")
    logger.info(f"Starting Lethe ML CLI (version {__version__})")
    
    try:
        parser.print_help()
        sys.exit(1)
            
    except KeyboardInterrupt:
        logger.info("Operation cancelled by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"Error: {e}")
        if args.verbose:
            logger.exception("Full traceback:")
        sys.exit(1)
    
    logger.info("Operation completed successfully")


if __name__ == "__main__":
    main()

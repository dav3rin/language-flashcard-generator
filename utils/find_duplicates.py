#!/usr/bin/env python3
"""
Utility script to find and optionally remove duplicates from frequency list files.

Usage:
    python utils/find_duplicates.py <file_path> [--remove] [--output <output_path>]
    
Examples:
    # Find duplicates only
    python utils/find_duplicates.py frequency_lists/zulu_from_claude.txt
    
    # Remove duplicates and save to new file
    python utils/find_duplicates.py frequency_lists/zulu_from_claude.txt --remove --output frequency_lists/zulu_cleaned.txt
    
    # Remove duplicates in place (overwrite original)
    python utils/find_duplicates.py frequency_lists/zulu_from_claude.txt --remove
"""

import argparse
from pathlib import Path
from typing import List, Tuple, Dict
from collections import defaultdict


def parse_line(line: str) -> Tuple[str, str]:
    """Parse a line into word and translation."""
    parts = line.strip().split(',', 1)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    return parts[0].strip(), ""


def find_duplicates(file_path: Path) -> Tuple[List[Tuple[int, str, str]], Dict[str, List[int]]]:
    """
    Find duplicates in the frequency list file.
    
    Returns:
        - List of (line_number, word, translation) tuples
        - Dictionary mapping each word to list of line numbers where it appears
    """
    entries = []
    word_to_lines = defaultdict(list)
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
                
            word, translation = parse_line(line)
            entries.append((line_num, word, translation))
            word_to_lines[word].append(line_num)
    
    # Find words that appear more than once
    duplicates = {word: lines for word, lines in word_to_lines.items() if len(lines) > 1}
    
    return entries, duplicates


def remove_duplicates(entries: List[Tuple[int, str, str]]) -> List[Tuple[str, str]]:
    """
    Remove duplicates, keeping the first occurrence of each word.
    
    Returns:
        List of (word, translation) tuples with duplicates removed
    """
    seen = set()
    unique_entries = []
    
    for line_num, word, translation in entries:
        if word not in seen:
            seen.add(word)
            unique_entries.append((word, translation))
    
    return unique_entries


def print_duplicate_report(duplicates: Dict[str, List[int]], entries: List[Tuple[int, str, str]]):
    """Print a detailed report of duplicates found."""
    if not duplicates:
        print("✓ No duplicates found!")
        return
    
    print(f"\n⚠️  Found {len(duplicates)} duplicate words:\n")
    
    # Create a mapping from line number to entry for quick lookup
    line_to_entry = {line_num: (word, trans) for line_num, word, trans in entries}
    
    for word, line_numbers in sorted(duplicates.items()):
        print(f"Word: '{word}' appears {len(line_numbers)} times:")
        for line_num in line_numbers:
            _, translation = line_to_entry[line_num]
            print(f"  Line {line_num}: {word},{translation}")
        print()


def save_cleaned_file(unique_entries: List[Tuple[str, str]], output_path: Path):
    """Save the cleaned entries to a file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for word, translation in unique_entries:
            f.write(f"{word},{translation}\n")
    
    print(f"✓ Saved {len(unique_entries)} unique entries to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Find and optionally remove duplicates from frequency list files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('file_path', type=Path, help='Path to the frequency list file')
    parser.add_argument('--remove', action='store_true', help='Remove duplicates')
    parser.add_argument('--output', type=Path, help='Output file path (default: overwrites input file if --remove is used)')
    
    args = parser.parse_args()
    
    # Check if file exists
    if not args.file_path.exists():
        print(f"Error: File not found: {args.file_path}")
        return 1
    
    # Find duplicates
    print(f"Analyzing file: {args.file_path}")
    entries, duplicates = find_duplicates(args.file_path)
    print(f"Total entries: {len(entries)}")
    
    # Print duplicate report
    print_duplicate_report(duplicates, entries)
    
    # Remove duplicates if requested
    if args.remove:
        unique_entries = remove_duplicates(entries)
        removed_count = len(entries) - len(unique_entries)
        
        print(f"\nRemoving {removed_count} duplicate entries...")
        print(f"Unique entries: {len(unique_entries)}")
        
        # Determine output path
        output_path = args.output if args.output else args.file_path
        
        # Confirm if overwriting original file
        if output_path == args.file_path:
            response = input(f"\n⚠️  This will overwrite the original file. Continue? [y/N]: ")
            if response.lower() != 'y':
                print("Cancelled.")
                return 0
        
        save_cleaned_file(unique_entries, output_path)
    elif duplicates:
        print(f"\nTo remove duplicates, run with --remove flag")
    
    return 0


if __name__ == '__main__':
    exit(main())

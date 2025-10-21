#!/bin/bash
# Convenience script for running tests with various options

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Frequency Allocation RL - Test Suite${NC}"
echo -e "${BLUE}========================================${NC}\n"

# Parse command line arguments
COVERAGE=false
VERBOSE=false
MARKERS=""
SPECIFIC_TEST=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --cov|--coverage)
            COVERAGE=true
            shift
            ;;
        -v|--verbose)
            VERBOSE=true
            shift
            ;;
        -m|--marker)
            MARKERS="-m $2"
            shift 2
            ;;
        -k|--keyword)
            SPECIFIC_TEST="-k $2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: ./test_all.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --cov, --coverage     Run tests with coverage report"
            echo "  -v, --verbose         Run tests with verbose output"
            echo "  -m, --marker MARKER   Run only tests with specific marker"
            echo "  -k, --keyword KEYWORD Run only tests matching keyword"
            echo "  -h, --help            Show this help message"
            echo ""
            echo "Examples:"
            echo "  ./test_all.sh --cov                    # Run with coverage"
            echo "  ./test_all.sh -v                       # Run with verbose output"
            echo "  ./test_all.sh -m unit                  # Run only unit tests"
            echo "  ./test_all.sh -k test_reset            # Run tests matching 'test_reset'"
            echo "  ./test_all.sh --cov -v                 # Coverage with verbose"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Build pytest command
PYTEST_CMD="pytest tests/"

if [ "$VERBOSE" = true ]; then
    PYTEST_CMD="$PYTEST_CMD -v"
fi

if [ -n "$MARKERS" ]; then
    PYTEST_CMD="$PYTEST_CMD $MARKERS"
fi

if [ -n "$SPECIFIC_TEST" ]; then
    PYTEST_CMD="$PYTEST_CMD $SPECIFIC_TEST"
fi

if [ "$COVERAGE" = true ]; then
    PYTEST_CMD="$PYTEST_CMD --cov=src --cov-report=html --cov-report=term-missing"
    echo -e "${YELLOW}Running tests with coverage...${NC}\n"
else
    echo -e "${YELLOW}Running tests...${NC}\n"
fi

# Run tests
eval $PYTEST_CMD
TEST_EXIT_CODE=$?

# Print results
echo ""
if [ $TEST_EXIT_CODE -eq 0 ]; then
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}All tests passed! ✓${NC}"
    echo -e "${GREEN}========================================${NC}"

    if [ "$COVERAGE" = true ]; then
        echo -e "\n${BLUE}Coverage report generated in htmlcov/index.html${NC}"
    fi
else
    echo -e "${RED}========================================${NC}"
    echo -e "${RED}Some tests failed! ✗${NC}"
    echo -e "${RED}========================================${NC}"
fi

# Exit with test exit code
exit $TEST_EXIT_CODE

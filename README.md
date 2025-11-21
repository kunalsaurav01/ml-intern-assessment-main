#AI/ML Intern Assignment

Welcome to the AI/ML Intern assignment! This project is designed to test your core Python skills and your ability to design and build a clean and efficient system from scratch.

## Quick Start

1. Clone or fork this repository.
2. Install the required dependencies: `pip install -r requirements.txt`
3. Run the trigram model: `cd ml-assignment/src && python generate.py`
4. (Optional) Run attention demo: `cd attention-task && python demo.py`

## Project Status: COMPLETED

Both Task 1 (Trigram Language Model) and Task 2 (Scaled Dot-Product Attention) have been fully implemented with comprehensive testing and documentation.

## What's Implemented

### Task 1: Trigram Language Model ✓
- Complete N-gram (N=3) implementation with probabilistic sampling
- Text cleaning and preprocessing utilities
- Training on Alice's Adventures in Wonderland from Project Gutenberg
- Text generation with proper probability distribution
- Comprehensive documentation

**Location**: `ml-assignment/`

**Quick Test**:
```bash
cd ml-assignment/src
python generate.py
```

### Task 2: Scaled Dot-Product Attention (Optional) ✓
- Complete NumPy-only implementation
- Support for causal and padding masks
- Comprehensive test suite (all tests pass)
- Four demonstration scenarios
- Detailed documentation

**Location**: `attention-task/`

**Quick Test**:
```bash
cd attention-task
python demo.py
python test_attention.py
```

## Instructions

1. **Dependencies**: All required packages are listed in `requirements.txt` (pytest, numpy)
2. **Run instructions**: See `ml-assignment/README.md` for detailed usage
3. **Design documentation**: See `ml-assignment/evaluation.md` for comprehensive design choices
4. **Testing**: Both tasks include working tests and demonstrations

For more detailed instructions, please refer to the `assignment.md` file.

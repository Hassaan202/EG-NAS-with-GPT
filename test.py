import os

path = "eval_results/eval-search-train_cifar10-20250827-064106" 

# Check permissions
print("Exists:", os.path.exists(path))
print("Readable:", os.access(path, os.R_OK))
print("Writable:", os.access(path, os.W_OK))
print("Executable (can cd into):", os.access(path, os.X_OK))

# Try writing a test file
test_file = os.path.join(path, "test_write.txt")
try:
    with open(test_file, "w") as f:
        f.write("test")
    print("✅ Write test succeeded:", test_file)
    # os.remove(test_file)  # cleanup
except Exception as e:
    print("❌ Write test failed:", e)

using System;
using System.IO;

// HGB1 encodes numeric regression trees. Leaf values already include shrinkage.
public sealed class Trees
{
    private struct Node
    {
        public int Feature, Left, Right;
        public double Threshold, Value;
        public bool MissingLeft;
    }

    private readonly Node[][] trees;
    private readonly int features;
    private readonly double baseline;

    public Trees(string file)
    {
        using (var input = new BinaryReader(File.OpenRead(file)))
        {
            if (input.ReadUInt32() != 0x31424748U)
                throw new InvalidDataException("Expected an HGB1 model.");
            features = input.ReadInt32();
            baseline = input.ReadDouble();
            int count = input.ReadInt32();
            if (features <= 0 || count <= 0 || count > input.BaseStream.Length / 33)
                throw new InvalidDataException("Invalid feature or tree count.");
            trees = new Node[count][];
            for (int t = 0; t < count; ++t)
            {
                int n = input.ReadInt32();
                if (n <= 0 || n > (input.BaseStream.Length - input.BaseStream.Position) / 29)
                    throw new InvalidDataException("Invalid node count.");
                Node[] tree = trees[t] = new Node[n];
                for (int i = 0; i < n; ++i)
                {
                    Node node = new Node();
                    node.Feature = input.ReadInt32();
                    node.Threshold = input.ReadDouble();
                    node.Left = input.ReadInt32();
                    node.Right = input.ReadInt32();
                    byte missing = input.ReadByte();
                    node.MissingLeft = missing == 1;
                    node.Value = input.ReadDouble();
                    if (missing > 1 || node.Feature < -1 || node.Feature >= features ||
                        (node.Feature >= 0 && (node.Left <= i || node.Right <= i ||
                        node.Left >= n || node.Right >= n)))
                        throw new InvalidDataException("Invalid node or child index.");
                    tree[i] = node;
                }
            }
            if (input.BaseStream.Position != input.BaseStream.Length)
                throw new InvalidDataException("Unexpected bytes after the last tree.");
        }
    }

    public double Predict(double[] x)
    {
        if (x == null || x.Length != features)
            throw new ArgumentException("Feature count differs from the trained model.", "x");
        double sum = baseline;
        for (int t = 0; t < trees.Length; ++t)
        {
            Node[] tree = trees[t];
            int i = 0;
            while (tree[i].Feature >= 0)
            {
                // The Python feature builder rounds inputs to float32 before fitting.
                double value = (float)x[tree[i].Feature];
                bool left = double.IsNaN(value) ? tree[i].MissingLeft : value <= tree[i].Threshold;
                i = left ? tree[i].Left : tree[i].Right;
            }
            sum += tree[i].Value;
        }
        return Math.Max(1.0, Math.Exp(sum) - 1.0);
    }
}

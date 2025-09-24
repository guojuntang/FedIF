class BaseAlgo:
    """
    Base class for all algorithms.
    """

    def __init__(self):
        pass
    
    def solver(self, args):
        """
        Main function to run the algorithm.
        """
        raise NotImplementedError("Solver method not implemented in base class.")
    
    def get_path(self, file_path, repeat, args):
        """
        Get the result path for saving results.
        """
        raise NotImplementedError("Get path method not implemented in base class.")

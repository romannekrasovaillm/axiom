class ClearingScheduler:
    def close_business_day(self, cutoff):
        return cutoff.isoformat()

/*
 * CnuasGPU - kernel driver.
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#include <linux/atomic.h>
#include <linux/cdev.h>
#include <linux/delay.h>
#include <linux/device.h>
#include <linux/fs.h>
#include <linux/idr.h>
#include <linux/init.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/kernel.h>
#include <linux/list.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/pci.h>
#include <linux/sched.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/wait.h>

#include "cnuasgpu.h"

MODULE_LICENSE("GPL");
MODULE_AUTHOR("PacketFive / Project Cnuas");
MODULE_DESCRIPTION("CnuasGPU virtual GPU driver");
MODULE_VERSION(CNUASGPU_DRV_VERSION);

static dev_t cnuasgpu_devt;
static struct class *cnuasgpu_class;
static DEFINE_IDA(cnuasgpu_minor_ida);

static int cnuasgpu_link_status(struct cnuasgpu_device *hd, void __user *arg);
static int cnuasgpu_link_send(struct cnuasgpu_device *hd, void __user *arg);
static int cnuasgpu_link_recv(struct cnuasgpu_device *hd, void __user *arg);

static const struct pci_device_id cnuasgpu_pci_ids[] = {
	{ PCI_DEVICE(CNUASGPU_VENDOR_ID, CNUASGPU_DEVICE_ID) },
	{ 0 },
};
MODULE_DEVICE_TABLE(pci, cnuasgpu_pci_ids);

static inline u32 cnuasgpu_read(struct cnuasgpu_device *hd, u32 reg)
{
	return readl(hd->bar0 + reg);
}

static inline void cnuasgpu_write(struct cnuasgpu_device *hd, u32 reg, u32 val)
{
	writel(val, hd->bar0 + reg);
}

static int cnuasgpu_open(struct inode *inode, struct file *filp)
{
	struct cnuasgpu_device *hd;
	struct cnuasgpu_fctx *fctx;

	hd = container_of(inode->i_cdev, struct cnuasgpu_device, cdev);

	fctx = kzalloc(sizeof(*fctx), GFP_KERNEL);
	if (!fctx)
		return -ENOMEM;
	fctx->hd = hd;
	INIT_LIST_HEAD(&fctx->allocs);

	filp->private_data = fctx;
	return 0;
}

static int cnuasgpu_release(struct inode *inode, struct file *filp)
{
	struct cnuasgpu_fctx *fctx = filp->private_data;
	struct cnuasgpu_device *hd = fctx->hd;
	struct cnuasgpu_alloc_node *node, *tmp;
	u64 reclaimed = 0;
	unsigned int reclaimed_n = 0;

	mutex_lock(&hd->alloc_lock);
	list_for_each_entry_safe(node, tmp, &fctx->allocs, fnode) {
		list_del(&node->node);
		list_del(&node->fnode);
		hd->used_bytes -= node->size;
		reclaimed += node->size;
		reclaimed_n++;
		kfree(node);
	}
	mutex_unlock(&hd->alloc_lock);

	if (reclaimed_n)
		dev_dbg(&hd->pdev->dev,
			"release: reclaimed %u allocations (%llu bytes)\n",
			reclaimed_n, reclaimed);

	kfree(fctx);
	return 0;
}

static int cnuasgpu_get_info(struct cnuasgpu_device *hd, void __user *arg)
{
	struct cnuasgpu_info info;

	info.gpu_id = cnuasgpu_read(hd, CNUASGPU_REG_GPU_ID);
	info.sm_count = cnuasgpu_read(hd, CNUASGPU_REG_SM_COUNT);
	info.lanes_per_sm = cnuasgpu_read(hd, CNUASGPU_REG_LANES_PER_SM);
	info.tensor_size = cnuasgpu_read(hd, CNUASGPU_REG_TENSOR_SIZE);
	info.devmem_size = hd->bar1_size;
	info.devmem_used = hd->used_bytes;
	info.fw_version = cnuasgpu_read(hd, CNUASGPU_REG_FW_VERSION);
	info.revision = cnuasgpu_read(hd, CNUASGPU_REG_REVISION);

	if (copy_to_user(arg, &info, sizeof(info)))
		return -EFAULT;

	return 0;
}

static int cnuasgpu_alloc(struct cnuasgpu_fctx *fctx, void __user *arg)
{
	struct cnuasgpu_device *hd = fctx->hd;
	struct cnuasgpu_alloc req;
	struct cnuasgpu_alloc_node *node;
	int rc = 0;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;

	if (req.size == 0)
		return -EINVAL;

	req.size = ALIGN(req.size, PAGE_SIZE);

	node = kzalloc(sizeof(*node), GFP_KERNEL);
	if (!node)
		return -ENOMEM;

	mutex_lock(&hd->alloc_lock);
	if (hd->next_offset + req.size > hd->bar1_size) {
		rc = -ENOMEM;
		goto out;
	}

	node->offset = hd->next_offset;
	node->size = req.size;
	list_add(&node->node, &hd->allocs);
	list_add(&node->fnode, &fctx->allocs);

	req.dev_offset = node->offset;
	hd->next_offset += req.size;
	hd->used_bytes += req.size;
out:
	mutex_unlock(&hd->alloc_lock);

	if (rc) {
		kfree(node);
		return rc;
	}

	if (copy_to_user(arg, &req, sizeof(req)))
		return -EFAULT;
	return 0;
}

static int cnuasgpu_free(struct cnuasgpu_fctx *fctx, void __user *arg)
{
	struct cnuasgpu_device *hd = fctx->hd;
	u64 offset;
	struct cnuasgpu_alloc_node *node, *tmp;
	int rc = -EINVAL;

	if (copy_from_user(&offset, arg, sizeof(offset)))
		return -EFAULT;

	mutex_lock(&hd->alloc_lock);
	list_for_each_entry_safe(node, tmp, &fctx->allocs, fnode) {
		if (node->offset == offset) {
			list_del(&node->node);
			list_del(&node->fnode);
			hd->used_bytes -= node->size;
			kfree(node);
			rc = 0;
			break;
		}
	}
	mutex_unlock(&hd->alloc_lock);
	return rc;
}

static int cnuasgpu_memcpy(struct cnuasgpu_device *hd, void __user *arg)
{
	struct cnuasgpu_memcpy req;
	void __user *user_ptr;
	void __iomem *dev_ptr;
	void *bounce;
	size_t chunk;
	size_t remaining;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;

	if (req.dev_offset + req.size > hd->bar1_size)
		return -EINVAL;

	if (req.direction != CNUASGPU_MEMCPY_H2D &&
	    req.direction != CNUASGPU_MEMCPY_D2H &&
	    req.direction != CNUASGPU_MEMCPY_D2D)
		return -EINVAL;

	user_ptr = (void __user *)(uintptr_t)req.user_ptr;
	dev_ptr = hd->bar1 + req.dev_offset;

	if (req.direction == CNUASGPU_MEMCPY_D2D) {
		void __iomem *src = hd->bar1 + req.user_ptr;
		memcpy_toio(dev_ptr, (void *)src, req.size);
		return 0;
	}

	bounce = kmalloc(min_t(size_t, req.size, PAGE_SIZE * 16), GFP_KERNEL);
	if (!bounce)
		return -ENOMEM;

	remaining = req.size;
	while (remaining) {
		chunk = min_t(size_t, remaining, PAGE_SIZE * 16);

		if (req.direction == CNUASGPU_MEMCPY_H2D) {
			if (copy_from_user(bounce, user_ptr, chunk)) {
				kfree(bounce);
				return -EFAULT;
			}
			memcpy_toio(dev_ptr, bounce, chunk);
		} else {
			memcpy_fromio(bounce, dev_ptr, chunk);
			if (copy_to_user(user_ptr, bounce, chunk)) {
				kfree(bounce);
				return -EFAULT;
			}
		}

		user_ptr += chunk;
		dev_ptr += chunk;
		remaining -= chunk;
	}

	kfree(bounce);
	return 0;
}

static long cnuasgpu_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
	struct cnuasgpu_fctx *fctx = filp->private_data;
	struct cnuasgpu_device *hd = fctx->hd;
	void __user *p = (void __user *)arg;

	switch (cmd) {
	case CNUASGPU_IOC_INFO:
		return cnuasgpu_get_info(hd, p);
	case CNUASGPU_IOC_ALLOC:
		return cnuasgpu_alloc(fctx, p);
	case CNUASGPU_IOC_FREE:
		return cnuasgpu_free(fctx, p);
	case CNUASGPU_IOC_MEMCPY:
		return cnuasgpu_memcpy(hd, p);
	case CNUASGPU_IOC_LINK_STATUS:
		return cnuasgpu_link_status(hd, p);
	case CNUASGPU_IOC_LINK_SEND:
		return cnuasgpu_link_send(hd, p);
	case CNUASGPU_IOC_LINK_RECV:
		return cnuasgpu_link_recv(hd, p);
	default:
		return -ENOTTY;
	}
}

static int cnuasgpu_mmap(struct file *filp, struct vm_area_struct *vma)
{
	struct cnuasgpu_fctx *fctx = filp->private_data;
	struct cnuasgpu_device *hd = fctx->hd;
	unsigned long size = vma->vm_end - vma->vm_start;
	unsigned long offset = vma->vm_pgoff << PAGE_SHIFT;

	if (offset + size > hd->bar1_size)
		return -EINVAL;

	vma->vm_page_prot = pgprot_writecombine(vma->vm_page_prot);

	return io_remap_pfn_range(vma, vma->vm_start,
				  (hd->bar1_phys + offset) >> PAGE_SHIFT,
				  size, vma->vm_page_prot);
}

static const struct file_operations cnuasgpu_fops = {
	.owner = THIS_MODULE,
	.open = cnuasgpu_open,
	.release = cnuasgpu_release,
	.unlocked_ioctl = cnuasgpu_ioctl,
	.mmap = cnuasgpu_mmap,
};

static ssize_t gpu_id_show(struct device *dev, struct device_attribute *attr,
			   char *buf)
{
	struct cnuasgpu_device *hd = dev_get_drvdata(dev);
	return sprintf(buf, "%u\n", cnuasgpu_read(hd, CNUASGPU_REG_GPU_ID));
}
static DEVICE_ATTR_RO(gpu_id);

static ssize_t sm_count_show(struct device *dev, struct device_attribute *attr,
			     char *buf)
{
	struct cnuasgpu_device *hd = dev_get_drvdata(dev);
	return sprintf(buf, "%u\n", cnuasgpu_read(hd, CNUASGPU_REG_SM_COUNT));
}
static DEVICE_ATTR_RO(sm_count);

static ssize_t devmem_size_show(struct device *dev,
				struct device_attribute *attr, char *buf)
{
	struct cnuasgpu_device *hd = dev_get_drvdata(dev);
	return sprintf(buf, "%llu\n", hd->bar1_size);
}
static DEVICE_ATTR_RO(devmem_size);

static ssize_t devmem_used_show(struct device *dev,
				struct device_attribute *attr, char *buf)
{
	struct cnuasgpu_device *hd = dev_get_drvdata(dev);
	return sprintf(buf, "%llu\n", hd->used_bytes);
}
static DEVICE_ATTR_RO(devmem_used);

static ssize_t link_up_show(struct device *dev,
			    struct device_attribute *attr, char *buf)
{
	struct cnuasgpu_device *hd = dev_get_drvdata(dev);
	u32 v = cnuasgpu_read(hd, CNUASGPU_REG_LINK_STATUS);
	return sprintf(buf, "%u\n", !!(v & CNUASGPU_LINK_STATUS_UP));
}
static DEVICE_ATTR_RO(link_up);

static ssize_t link_rx_ready_show(struct device *dev,
				  struct device_attribute *attr, char *buf)
{
	struct cnuasgpu_device *hd = dev_get_drvdata(dev);
	u32 v = cnuasgpu_read(hd, CNUASGPU_REG_LINK_STATUS);
	return sprintf(buf, "%u\n", !!(v & CNUASGPU_LINK_STATUS_RX_READY));
}
static DEVICE_ATTR_RO(link_rx_ready);

static struct attribute *cnuasgpu_attrs[] = {
	&dev_attr_gpu_id.attr,
	&dev_attr_sm_count.attr,
	&dev_attr_devmem_size.attr,
	&dev_attr_devmem_used.attr,
	&dev_attr_link_up.attr,
	&dev_attr_link_rx_ready.attr,
	NULL,
};
ATTRIBUTE_GROUPS(cnuasgpu);

static irqreturn_t cnuasgpu_irq(int irq, void *data)
{
	struct cnuasgpu_device *hd = data;
	u32 status = cnuasgpu_read(hd, CNUASGPU_REG_IRQ_STATUS);

	if (!status)
		return IRQ_NONE;

	if (status & CNUASGPU_IRQ_LINK_TX_DONE) {
		atomic_set(&hd->link_tx_done, 1);
		wake_up_interruptible(&hd->link_tx_wq);
	}
	if (status & CNUASGPU_IRQ_LINK_RX_AVAIL) {
		atomic_set(&hd->link_rx_avail, 1);
		wake_up_interruptible(&hd->link_rx_wq);
	}

	cnuasgpu_write(hd, CNUASGPU_REG_IRQ_STATUS, status);
	return IRQ_HANDLED;
}

